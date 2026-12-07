"""Remove equal-energy, spatially constant versus centered patch residuals at physical block 24."""
import gc
import json
from pathlib import Path
import time
import numpy as np
import torch
from block_probe import CASES, WARM, LENGTH, OUT, pack, identical, uniform_keyframe_ids

RESULT=OUT/'equal_energy'
STAT=('target_rms','full_update_rms','common_rms','spatial_rms','actual_rms','special_max_abs')

def load_reference(native):
    ref=dict(poses=np.load(native/'poses.npy'))
    with np.load(native/'depth_samples.npz') as f:
        for key in ('depth','confidence','intrinsics'):ref[key]=f[key]
    return ref

def paired_forward(model,result,state,seq,start,full_skip=None):
    native=result/'native'/seq
    m=json.loads((native/'meta.json').read_text())
    ref=load_reference(native)
    assert ref['poses'].shape[0]==LENGTH and len(ref['depth'])==LENGTH
    manifest=json.loads(Path(m['manifest']).read_text())
    keys=set(uniform_keyframe_ids(manifest['frames'],prefix=8));prefix=start-WARM
    records={a:[] for a in ('b01','b02')}
    energy={a:[] for a in records};times={a:[] for a in records}
    ordids=[]
    full_ref=load_reference(result/full_skip/seq) if full_skip else None
    print(result.parents[1].name,'start',seq,flush=True)
    gc.collect()
    with model.create_stream(output_device='cuda') as stream:
        for rid in range(prefix,start+LENGTH):
            x=model.prepare(manifest['images'][rid]).to('cuda')
            persistent=(rid<prefix+8 or rid in keys)
            state['arm']=None
            t=time.perf_counter()
            pred=stream.online(x,persistent=persistent)
            if rid<start:continue
            orig=pack(pred)
            ij=rid-start
            identical(orig,{k:v[ij:ij+1] for k,v in ref.items()})
            nt=time.perf_counter()-t
            if not persistent:
                ordids.append(rid)
                if full_ref is not None and len(ordids)<=3:
                    state['arm']='both'
                    tested=pack(stream.online(x,persistent=False))
                    identical(tested,{k:v[ij:ij+1] for k,v in full_ref.items()})
            for a in records:
                if persistent:
                    records[a].append(orig);times[a].append(nt);continue
                state['arm']=a;state['stats']=None
                t=time.perf_counter()
                intervention=stream.online(x,persistent=False)
                torch.cuda.synchronize()
                times[a].append(time.perf_counter()-t)
                records[a].append(pack(intervention))
                energy[a].append(state['stats'].cpu().numpy().copy())
    state['arm']=None
    stats={a:np.stack(e) for a,e in energy.items()}
    return native,m,ref,records,times,ordids,stats

def run(model):
    result=RESULT/'runs/clips'
    result.mkdir(parents=True,exist_ok=True)
    link=result/'native'
    if not link.exists():link.symlink_to(OUT/'runs/clips/native',target_is_directory=True)
    state={'arm':None,'stats':None}
    pre,finish=model._compiled[11]
    def intervene(x,attention):
        y=finish(x,attention)
        if state['arm'] is None:return y
        assert x.shape[-2]==581 and x.shape==y.shape
        delta=y[...,:576,:].float()-x[...,:576,:].float()
        common=delta.mean(dim=-2,keepdim=True)
        centered=delta-common
        rms=lambda a:a.square().mean().sqrt()
        nc,ns=rms(common),rms(centered)
        target=torch.minimum(nc,ns)
        part,norm=(common,nc) if state['arm']=='b01' else (centered,ns)
        patch=(y[...,:576,:].float()-(target/norm.clamp_min(1e-20))*part).to(y.dtype)
        new=torch.cat((patch,y[...,576:,:]),dim=-2)
        special=(new[...,576:,:].float()-y[...,576:,:].float()).abs().max()
        state['stats']=torch.stack((target,rms(delta),nc,ns,rms(patch.float()-y[...,:576,:].float()),special))
        return new
    model._compiled[11]=(pre,intervene)
    for split,seq,start,root in CASES:
        if all((result/a/seq/'meta.json').is_file() for a in ('b01','b02')):continue
        native,m,ref,records,times,ordids,stats=paired_forward(model,result,state,seq,start)
        assert np.array_equal(stats['b01'][:,:4],stats['b02'][:,:4])
        for a in records:
            dest=result/a/seq;dest.mkdir(exist_ok=True,parents=True)
            data={k:np.concatenate([r[k] for r in records[a]]) for k in ref}
            assert all(np.isfinite(v).all() for v in data.values())
            e=stats[a]
            assert np.isfinite(e).all() and (e[:,5]==0).all()
            np.save(dest/'poses.npy',data.pop('poses'))
            np.savez(dest/'depth_samples.npz',ids=m['raw_ids'],**data)
            np.savez(dest/'timing.npz',seconds=times[a])
            np.savez(dest/'energy.npz',ids=ordids,**dict(zip(STAT,e.T)))
            alink=dest/'anchors.npz'
            if not alink.exists():alink.symlink_to(native/'anchors.npz')
            md={**m,'policy':a,'physical_block':24,'target_component':'space_mean' if a=='b01' else 'space_centered',
                'native_equal_checks':LENGTH,'timing_scope':'diagnostic only; shared native keys and energy measurement'}
            tmp=dest/'meta.tmp';tmp.write_text(json.dumps(md,indent=2));tmp.replace(dest/'meta.json')
        print('equal-energy complete',seq,'actual/target', {a:float(np.median(stats[a][:,4]/stats[a][:,0])) for a in records},flush=True)
    print('equal-energy finished all scenes',flush=True)
