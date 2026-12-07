"""Paired ordinary-frame physical block interventions against an identical native map."""
import gc
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from lingbot_map2.aggregator.base import unpack_tokens
from lingbot_map2.utils.load_fn import uniform_keyframe_ids
from lingbot_map2.utils.pose_enc import decode_predictions
from geometry_state_features import fields,observe

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/lingbot_block_geometry'
REF=ROOT/'evaluation/lingbot2_vs_abot_20261130'
INPUT=ROOT/'outputs/lingbot2_internal_compute/inputs'
EXT=ROOT/'outputs/lingbot_pruning_guided/inputs'
BLOCKS=(9,10,23,24,37,38)
ARMS=('native',)+tuple(f'b{i:02d}' for i in BLOCKS)
WARM,LENGTH=64,96
CASES=[
 ('dev','7scenes/office',256,REF),('dev','kitti/09',640,REF),
 ('confirm','7scenes/chess_seq-03',400,EXT),('confirm','kitti/07',700,REF),
 ('dev','7scenes/fire_seq-03',128,INPUT),('dev','vbr/diag_train0_processed_aligned',384,REF),
 ('confirm','7scenes/redkitchen_seq-03',384,EXT),('confirm','vbr/colosseo_train0_processed_aligned',1024,REF),
 ('confirm','7scenes/pumpkin_seq-07',160,INPUT),('confirm','kitti/00',1670,REF)]
TAPS={4,11,17,23}

def observe_item(dst,b,x,y):
    x=x.reshape(-1,x.shape[-2],x.shape[-1])
    y=y.reshape_as(x)
    rows=[];means=[]
    for xx,yy in zip(x,y):
        rows.append(observe(b,xx[None],yy[None]))
        means.append((yy[5:].float()-xx[5:].float()).mean(0).half())
    dst[b]=(torch.stack(rows),torch.stack(means))

def read(stream,x,skip):
    # Reuse the compiled native operators for every retained physical block. Each
    # temporary page is rolled back by the enclosing finally, including on error.
    model=stream.model
    torch.compiler.cudagraph_mark_step_begin()
    rgb=model.prepare(x).detach().to(model.device,copy=True)
    agg=model._native.aggregator
    pool=stream._paged
    pool.begin()
    feats={}
    try:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            tok,spatial,temporal=agg.embed(rgb,stream._count)
            n,c=tok.shape[-2:]
            tok=tok.reshape(1,1,n,c)
            for i,block in enumerate(agg.global_blocks):
                fr=tok if skip==2*i+1 else agg.frame_blocks[i](tok.reshape(1,n,c),pos=spatial).reshape(1,1,n,c)
                if skip==2*i+2:
                    tok=fr
                else:
                    prep,finish=model._compiled[i]
                    p,q,k,v=prep(fr,temporal)
                    pool.write_packed(i,k,v)
                    out=pool.run(i,q[0].transpose(0,1).to(pool.dtype))
                    tok=unpack_tokens(finish(p,out),1,n,5)
                if i in TAPS:
                    feats[i]=torch.cat((fr,tok),dim=-1)
        with torch.autocast('cuda',enabled=False):
            pose,_=model._native.camera_head(feats[23].float(),stream._camera)
            depth,conf=model._native.depth_head([feats[i].float() for i in sorted(TAPS)],images=rgb.float(),patch_start_idx=5)
        return decode_predictions(dict(pose_enc=pose,depth=depth,depth_conf=conf),rgb.shape[-2:],output_device=stream.output_device)
    finally:
        pool.rollback()

def add_observers(model):
    trace=[None]
    prevcompiled=model._compiled
    model._compiled=list(prevcompiled)
    for b in BLOCKS:
        i=(b-1)//2
        if b%2:
            mod=model._native.aggregator.frame_blocks[i]
            previous=mod.forward
            def local(x,*args,_fn=previous,_b=b,**kw):
                y=_fn(x,*args,**kw)
                if trace[0] is not None:
                    observe_item(trace[0],_b,x,y)
                return y
            mod.forward=local
        else:
            prep,fn=prevcompiled[i]
            def finish(p,out,_fn=fn,_b=b):
                y=_fn(p,out)
                if trace[0] is not None:
                    # Prefix packing groups all patch tokens first, then all specials.
                    frames=p.shape[-2]//581
                    xx=unpack_tokens(p,frames,581,5);yy=unpack_tokens(y,frames,581,5)
                    observe_item(trace[0],_b,xx,yy)
                return y
            model._compiled[i]=(prep,finish)
    return trace

def pack(pred):
    def cpu(t):
        return t.detach().float().cpu().numpy().copy()
    return dict(poses=cpu(pred['poses_c2w'].reshape(-1,4,4)),
                depth=cpu(pred['depth'].reshape(-1,288,512)[:,4::8,4::8]),
                intrinsics=cpu(pred['intrinsics'].reshape(-1,3,3)),
                confidence=cpu(pred['depth_conf'].reshape(-1,288,512)[:,4::8,4::8]))

def identical(a,b):
    for k in ('poses','depth','intrinsics','confidence'):
        if not np.array_equal(a[k],b[k]):raise RuntimeError(f'Native equality failed: {k}, max delta={np.abs(a[k]-b[k]).max()}')

def run(model):
    trace=add_observers(model)
    for split,seq,start,root in CASES:
        run_case(model,trace,split,seq,start,root)
    print('finished all 10 scenes',flush=True)

def run_case(model,trace,split,seq,start,root):
    basedir=OUT/'runs/clips'
    if all((basedir/a/seq/'meta.json').exists() for a in ARMS):
        return
    mf=root/'data'/seq/'manifest.json'
    manifest=json.loads(mf.read_text())
    paths=manifest['images']
    keys=set(uniform_keyframe_ids(manifest['frames'],prefix=8))
    prefix=start-WARM
    iskey=lambda i:i<prefix+8 or i in keys
    need=range(prefix,start+LENGTH)
    if not all(isinstance(paths[i],str) and Path(paths[i]).is_file() for i in need):
        raise RuntimeError(f'Missing images in {seq}')
    records={a:[] for a in ARMS}
    timing={a:[] for a in ARMS}
    tracing=[];means=[];key_rows=[];key_ids=[]
    replay_count=0
    print('start',split,seq,start,flush=True)
    with model.create_stream(output_device='cuda') as stream:
        for rid in need:
            x=model.prepare(paths[rid]).to('cuda')
            trace[0]={}
            torch.cuda.synchronize()
            t=time.perf_counter()
            pred=stream.online(x,persistent=iskey(rid))
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-t
            if pred is None:
                trace[0]=None
                continue
            assert set(trace[0])==set(BLOCKS)
            tracing.append(torch.stack([trace[0][b][0] for b in BLOCKS],dim=1).cpu().numpy())
            means.append(torch.stack([trace[0][b][1] for b in BLOCKS],dim=1).cpu().numpy())
            trace[0]=None
            native=pack(pred)
            if iskey(rid):
                n=len(native['poses'])
                key_ids.extend(range(rid-n+1,rid+1))
                key_rows.append(native)
            if rid<start:
                continue
            records['native'].append(native)
            timing['native'].append(elapsed)
            for b in BLOCKS:
                name=f'b{b:02d}'
                if iskey(rid):
                    records[name].append(native)
                    timing[name].append(elapsed)
                    continue
                t=time.perf_counter()
                result=read(stream,x,b)
                torch.cuda.synchronize()
                timing[name].append(time.perf_counter()-t)
                records[name].append(pack(result))
            if not iskey(rid) and replay_count<3:
                # Unmodified read path and stock output must be identical, including
                # on the same cache after all interventions and their rollbacks.
                identical(native,pack(read(stream,x,None)))
                replay_count+=1
    assert replay_count==3
    def concatenate(rows,k):return np.concatenate([row[k] for row in rows])
    all_key={k:concatenate(key_rows,k) for k in native}
    # Full fresh native-key history is independent of the interwoven branches.
    pos=0
    gc.collect()
    with model.create_stream(output_device='cuda') as stream:
        for rid in key_ids:
            same=stream.online(model.prepare(paths[rid]).to('cuda'),persistent=True)
            if same is None:continue
            snap=pack(same); nxt=pos+len(snap['poses'])
            identical(snap,{k:v[pos:nxt] for k,v in all_key.items()});pos=nxt
    assert pos==len(key_ids)
    ids=np.arange(prefix,start+LENGTH)
    keys_mask=np.array([iskey(i) for i in ids])
    data=np.concatenate(tracing);mu=np.concatenate(means)
    assert data.shape==(len(ids),len(BLOCKS),len(fields)) and mu.shape[:2]==data.shape[:2]
    assert np.isfinite(data).all() and np.isfinite(mu).all()
    scoreids=ids[WARM:]
    for a in ARMS:
        dest=basedir/a/seq;dest.mkdir(parents=True,exist_ok=True)
        d={k:concatenate(records[a],k) for k in native}
        assert all(np.isfinite(v).all() for v in d.values())
        np.save(dest/'poses.npy',d['poses'])
        np.savez(dest/'depth_samples.npz',ids=scoreids,**{k:v for k,v in d.items() if k!='poses'})
        old=np.array(key_ids)<start
        np.savez(dest/'anchors.npz',ids=np.asarray(key_ids)[old],**{k:v[old] for k,v in all_key.items()})
        np.savez(dest/'timing.npz',seconds=timing[a])
        if a=='native':
            np.savez(dest/'trace.npz',ids=scoreids,blocks=BLOCKS,fields=fields,metrics=data[WARM:])
            np.savez(dest/'directions.npz',ids=ids,key=keys_mask,blocks=BLOCKS,mu=mu)
        meta=dict(policy=a,sequence=seq,group=split,manifest=str(mf),raw_ids=scoreids.tolist(),warmup_start=prefix,
                  commit_ids=sorted(i for i in scoreids.tolist() if iskey(i)),frames=LENGTH,
                  native_sanity_checks=replay_count,independent_native_key_checks=len(key_ids),
                  resolution=[512,288],timing_scope='diagnostic traces on native, shared keys, no throughput comparison')
        tmp=dest/'meta.tmp'
        tmp.write_text(json.dumps(meta,indent=2));tmp.replace(dest/'meta.json')
    print('completed',seq,start,'keys checked',len(key_ids),'residual trace',data.shape,flush=True)
    gc.collect()
