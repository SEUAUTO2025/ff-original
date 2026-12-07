"""Cross-layer shared-state causal scan on frozen LingBot, native resolution."""
import argparse
import signal
import faulthandler
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from lingbot_map2 import load_model
from lingbot_map2.aggregator.base import unpack_tokens
from lingbot_map2.utils.pose_enc import decode_predictions

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'evaluation/lingbot2_target_speed'))
sys.path.insert(0,str(ROOT/'experiments/lingbot_block_geometry'))
import fast_region
from block_probe import CASES,TAPS,pack,identical
OUT=ROOT/'outputs/lingbot_block_interactions'
ARCHIVE=ROOT/'outputs/lingbot_block_geometry/runs/clips'
CASES=sorted(CASES,key=lambda c:c[0]!='dev')


def name(blocks):
    return '-'.join(f'b{i:02d}' for i in sorted(blocks)) or 'native'


def atomic_npz(path,**arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,**arrays)
    tmp.replace(path)


def json_write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(path)


def metadata(scene):
    folder=ARCHIVE/'native'/scene
    meta=json.loads((folder/'meta.json').read_text())
    m=json.loads(Path(meta['manifest']).read_text())
    ids=np.array(meta['raw_ids'])
    with np.load(folder/'anchors.npz') as f:
        keys=sorted(list(map(int,f['ids']))+list(meta['commit_ids']))
    ordinary=ids[~np.isin(ids,keys)]
    chosen=ordinary[np.rint(np.linspace(0,len(ordinary)-1,24)).astype(int)]
    assert len(set(chosen))==24 and len(ordinary)>=24
    return folder,meta,m,ids,set(keys),chosen


def protocol():
    rows={}
    for group,scene,start,_root in CASES:
        folder,meta,m,ids,keys,chosen=metadata(scene)
        rows[scene]={'split':group,'start':start,'sample_ids':chosen.tolist(),'score_ids':ids.tolist(),'commits':sorted(keys),'native':str(folder)}
    data={'scene_sampling':'24 evenly spaced ordinal indices over ordinary frames within the original 96-frame window','resolution':[512,288],'key_history':'all original commits incl 64 input prefill','blocks':'one-based odd frame blocks, even global blocks','scenes':rows}
    json_write(OUT/'sampling.json',data)


def features(stream,x,routing,*,cache_prefix=False):
    """Compute a native read, optionally save input states of layers for branch replay."""
    model=stream.model
    torch.compiler.cudagraph_mark_step_begin()
    rgb=model.prepare(x).detach().to(model.device,copy=True)
    pool=stream._paged
    agg=model._native.aggregator
    pool.begin()
    try:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            tok,spatial,temporal=agg.embed(rgb,stream._count)
            n,c=tok.shape[-2:]
            tok=tok.reshape(1,1,n,c)
            cache={} if cache_prefix else None
            taps={}
            energy=[]
            for i in range(24):
                if cache_prefix:
                    cache[i]=tok.detach().clone()
                tok,fr=pair(model,pool,agg,tok,i,spatial,temporal,routing,energy if cache_prefix else None)
                if i in TAPS:
                    taps[i]=torch.cat((fr,tok),dim=-1)
            pred=heads(stream,taps,rgb)
    finally:
        pool.rollback()
    if cache_prefix:
        return pred,(rgb,spatial,temporal,cache,taps),torch.stack(energy).detach().cpu().numpy()
    return pred


def pair(model,pool,agg,tok,i,spatial,temporal,skip,energy):
    n,c=tok.shape[-2:]
    fr=tok if 2*i+1 in skip else agg.frame_blocks[i](tok.reshape(1,n,c),pos=spatial).reshape(1,1,n,c)
    if 2*i+2 in skip:
        out=fr
    else:
        prep,finish=model._compiled[i]
        p,q,k,v=prep(fr,temporal)
        pool.write_packed(i,k,v)
        att=pool.run(i,q[0].transpose(0,1).to(pool.dtype))
        out=unpack_tokens(finish(p,att),1,n,5)
    if energy is not None:
        energy.extend(((a.float()-b.float())[0,0,5:].square().mean(-1).sqrt().half() for a,b in ((fr,tok),(out,fr))))
    return out,fr


def heads(stream,taps,rgb):
    native=stream.model._native
    with torch.autocast('cuda',enabled=False):
        pose,_=native.camera_head(taps[23].float(),stream._camera)
        z,conf=native.depth_head([taps[i].float() for i in sorted(TAPS)],images=rgb.float(),patch_start_idx=5)
    return decode_predictions(dict(pose_enc=pose,depth=z,depth_conf=conf),rgb.shape[-2:],output_device=stream.output_device)


def branch(stream,cache,skip):
    torch.compiler.cudagraph_mark_step_begin()
    model=stream.model
    rgb,spatial,temporal,states,original_taps=cache
    pool=stream._paged
    first=(min(skip)-1)//2
    taps={k:v for k,v in original_taps.items() if k<first}
    tok=states[first]
    torch.compiler.cudagraph_mark_step_begin()
    pool.begin()
    try:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for i in range(first,24):
                tok,fr=pair(model,pool,model._native.aggregator,tok,i,spatial,temporal,skip,None)
                if i in TAPS:
                    taps[i]=torch.cat((fr,tok),dim=-1)
            return heads(stream,taps,rgb)
    finally:
        pool.rollback()


def cases(args):
    return [c for c in CASES if (args.split=='all' or c[0]==args.split) and (args.scene is None or c[1] in args.scene)]


def load_layouts(args):
    if args.group=='single':
        return [(i,) for i in range(1,49)]
    data=json.loads(Path(args.layouts).read_text())
    items=data['entries'] if isinstance(data,dict) else data
    vals=[tuple(sorted(x['blocks'] if isinstance(x,dict) else x)) for x in items]
    assert all(len(set(v))==len(v) and all(1<=x<=48 for x in v) for v in vals)
    return list(dict.fromkeys(vals))


def prepare_model(timing):
    torch.set_num_threads(4);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    w=ROOT/'weight/lingbot-map-v2-base-streaming'
    print('loading model',flush=True)
    # PyTorch's reduce-overhead preset here changes only triton.cudagraphs.
    # Thousands of unique branch suffixes otherwise cause shape-invariant graph re-records.
    # Keep Inductor kernels and numerics; the fair latency run uses the original graph mode.
    from unittest.mock import patch
    from contextlib import nullcontext
    compile_fn=torch.compile
    def compile_scan(*a,**kw):
        if kw.get('mode')=='reduce-overhead':
            kw['mode']='default'
        return compile_fn(*a,**kw)
    with nullcontext() if timing else patch.object(torch,'compile',compile_scan):
        model=load_model(w/'model_weights.pt',config=w/'config.json',compile=True,depth=True)
    gc.collect();gc.freeze()
    fast_region.install(model,'native')
    return model


def run_scan(model,args):
    arms=load_layouts(args)
    for split,scene,start,_ in cases(args):
        folder,meta,m,ids,keys,chosen=metadata(scene)
        base=OUT/'runs'/args.group/scene
        pending=[k for k in arms if not (base/(name(k)+'.npz')).is_file()]
        if not pending: continue
        indoor=scene.startswith('7scenes/')
        native_pose=np.load(folder/'poses.npy')
        with np.load(folder/'depth_samples.npz') as d:
            native_dense={k:d[k] for k in ('depth','intrinsics','confidence')}
        check_files={}
        for k in pending:
            if len(k)==1 and k[0] in (9,10,23,24,37,38):
                old=ARCHIVE/name(k)/scene
                check_files[k]=np.load(old/'poses.npy')
        rec={k:[] for k in pending};energies=[]
        print('start',args.group,split,scene,'arms',len(pending),flush=True)
        selected=set(map(int,chosen))
        with model.create_stream(output_device='cuda') as stream:
            for rid in range(meta['warmup_start'],int(chosen[-1])+1):
                if rid not in keys and rid not in selected:
                    continue
                x=model.prepare(m['images'][rid]).to('cuda')
                if rid in keys:
                    pred=stream.online(x,persistent=True)
                    if rid>=start:
                        idx=rid-start
                        expected={'poses':native_pose[idx:idx+1],**{k:t[idx:idx+1] for k,t in native_dense.items()}}
                        identical(expected,pack(pred))
                    continue
                idx=rid-start
                expected={'poses':native_pose[idx:idx+1],**{k:t[idx:idx+1] for k,t in native_dense.items()}}
                pred,cache,energy=features(stream,x,(),cache_prefix=True)
                identical(expected,pack(pred))
                energies.append(energy)
                for ix,k in enumerate(pending):
                    if not len(energies)-1 and ix%8==0:
                        print('initial read',scene,name(k),flush=True)
                    result=pack(branch(stream,cache,frozenset(k)))
                    if k in check_files:
                        assert np.array_equal(result['poses'][0],check_files[k][idx]), (scene,rid,k)
                    rec[k].append(result)
                del cache
                if (len(energies)-1)%6==0:
                    print('arrivals',scene,len(energies),'/',len(chosen), flush=True)
        if args.group=='single':
            e=np.stack(energies)
            assert e.shape==(len(chosen),48,576) and np.isfinite(e).all()
            atomic_npz(OUT/'native_trace'/scene/'energy.npz',ids=chosen,blocks=np.arange(1,49),energy=e)
        for k in pending:
            row=rec[k]
            arrays={p:np.concatenate([r[p] for r in row]) for p in ('poses','intrinsics')}
            if indoor: arrays['depth']=np.concatenate([r['depth'] for r in row])
            assert all(np.isfinite(v).all() for v in arrays.values())
            atomic_npz(base/(name(k)+'.npz'),ids=chosen,blocks=np.array(k),**arrays)
        print('done',args.group,scene,'measured',len(chosen),'arms',len(pending),flush=True)
        gc.collect()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--group',choices=['single','pair','multi','timing'],default='single')
    p.add_argument('--split',choices=['dev','confirm','all'],default='all')
    p.add_argument('--layouts')
    p.add_argument('--timing-out',type=Path,help='Store an independent repeat under this result directory.')
    p.add_argument('--scene',action='append')
    args=p.parse_args()
    if args.timing_out and args.group!='timing':
        p.error('--timing-out is supported only for timing')
    faulthandler.register(signal.SIGUSR1)
    protocol()
    with torch.inference_mode():
        model=prepare_model(args.group=='timing')
        if args.group=='timing':
            from timing import run
            run(model,args)
        else: run_scan(model,args)


if __name__=='__main__':
    main()
