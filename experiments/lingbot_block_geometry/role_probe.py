"""Factorial intervention on special and image patch residuals at physical global block 38."""
import json
import numpy as np
import torch
from equal_energy import paired_forward
from block_probe import CASES, LENGTH, OUT

def run(model):
    result=OUT/'roles38/runs/clips'
    result.mkdir(exist_ok=True,parents=True)
    for name in ('native','b38'):
        link=result/name
        if not link.exists():link.symlink_to(OUT/'runs/clips'/name,target_is_directory=True)
    state={'arm':None,'stats':None}
    prepare,finish=model._compiled[18]
    def intervene(x,attention):
        y=finish(x,attention)
        arm=state['arm']
        if arm is None:return y
        assert x.shape==y.shape and x.shape[-2]==581
        if arm=='both':return x
        assert arm in ('b01','b02')
        if arm=='b01':
            new=torch.cat((y[...,:576,:],x[...,576:,:]),dim=-2)
            kept=new[...,:576,:]-y[...,:576,:]
            removed=new[...,576:,:]-x[...,576:,:]
        else:
            new=torch.cat((x[...,:576,:],y[...,576:,:]),dim=-2)
            kept=new[...,576:,:]-y[...,576:,:]
            removed=new[...,:576,:]-x[...,:576,:]
        delta=new.float()-y.float()
        state['stats']=torch.stack([kept.abs().max(),removed.abs().max(),delta.square().mean().sqrt()])
        return new
    model._compiled[18]=(prepare,intervene)
    for split,seq,start,root in CASES:
        if all((result/a/seq/'meta.json').exists() for a in ('b01','b02')):continue
        native,m,ref,records,times,ordids,stats=paired_forward(model,result,state,seq,start,'b38')
        for a in records:
            folder=result/a/seq
            folder.mkdir(exist_ok=True,parents=True)
            e=stats[a]
            assert np.isfinite(e).all() and (e[:,:2]==0).all() and (e[:,2]>0).all() and len(ordids)>=3
            d={k:np.concatenate([r[k] for r in records[a]]) for k in ref}
            assert all(np.isfinite(v).all() for v in d.values())
            np.save(folder/'poses.npy',d.pop('poses'))
            np.savez(folder/'depth_samples.npz',ids=m['raw_ids'],**d)
            np.savez(folder/'timing.npz',seconds=times[a])
            np.savez(folder/'role_checks.npz',ids=ordids,kept_max_abs=e[:,0],removed_residual_max_abs=e[:,1],all_token_perturbation_rms=e[:,2])
            anchors=folder/'anchors.npz'
            if not anchors.exists():anchors.symlink_to(native/'anchors.npz')
            md={**m,'policy':a,'physical_block':38,'target_component':'camera_and_register' if a=='b01' else 'patch',
                'native_equal_checks':LENGTH,'both_off_equals_whole_skip_raw_ids':ordids[:3],
                'timing_scope':'diagnostic only; all blocks executed and output channels intervened'}
            tmp=folder/'meta.tmp';tmp.write_text(json.dumps(md,indent=2));tmp.replace(folder/'meta.json')
        print('roles38 complete',seq,flush=True)
    print('roles38 finished all scenes',flush=True)
