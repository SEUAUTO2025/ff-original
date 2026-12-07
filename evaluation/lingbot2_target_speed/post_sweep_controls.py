"""Replay memory, displaced, fixed, and random equal-budget routes on the same archived neural predictions."""
import json

import numpy as np

from common_keyframe_alignment import OUT, keyframe_reference
from residual_direction import REPORT, SCENES, truth_for
from score import sim3


def replay(split, scene, alpha):
    sequence = '7scenes/'+scene
    mem = OUT/split/'post_neural.memory2_384'/sequence
    sweep = OUT/split/'post_sweep.all_384'/sequence
    if not (mem/'meta.json').is_file() or not (sweep/'meta.json').is_file():
        return None
    np.testing.assert_array_equal(np.load(mem/'poses.npy'),np.load(sweep/'poses.npy'))
    meta,manifest,raw,gt,_,committed,_=keyframe_reference(split,sequence)
    poses=np.load(mem/'poses.npy')
    scale=sim3(poses[committed,:3,3],gt[committed,:3,3])[0]
    with np.load(mem/'depth_samples.npz') as data:
        mem_coarse,mem_depth,mem_tiles,ids=(data[k] for k in ('same_pass_coarse','depth','routed_tiles','ids'))
    with np.load(sweep/'depth_samples.npz') as data:
        baseline=data['same_pass_coarse']
        all_proposals=data['depth']
        np.testing.assert_array_equal(ids,data['ids'])
    np.testing.assert_array_equal(baseline,mem_coarse)
    memory=mem_tiles.reshape(-1,6,8)
    dense_mask=memory.repeat(6,axis=1).repeat(8,axis=2)
    region_error=np.abs(all_proposals[dense_mask]-mem_depth[dense_mask])
    max_rel=float(np.max(region_error/mem_depth[dense_mask]))
    if max_rel>1.e-4:
        raise ValueError(f'Tile-local sweep differs from deployed branch {max_rel}')
    ordinary=~np.isin(ids,raw[committed])
    truth=truth_for(manifest,ids)
    valid=(truth>0)&ordinary[:,None,None]
    z=baseline.astype('float64')*scale
    refined=z*np.exp(np.log(all_proposals.astype('float64')/baseline)*alpha)
    def errors(x):
        result=np.zeros_like(truth)
        np.divide(abs(x-truth),truth,where=valid,out=result)
        return result
    base=errors(z)
    delta=errors(refined)-base
    tile_delta=delta.reshape(-1,6,6,8,8).sum((2,4))
    fixed=np.zeros_like(memory).reshape(-1,48)
    fixed[np.ix_(ordinary,[3,14])]=True
    # Rank *total* AbsRel reduction per tile, preserving exact equal-budget, per-pixel objective.
    oracle=np.zeros_like(fixed)
    order=tile_delta.reshape(-1,48).argsort(axis=1)[:,:2]
    oracle[np.arange(len(ids))[:,None],order]=True
    oracle[~ordinary]=False
    simulated={'memory':memory,'displaced':np.roll(memory,(3,4),axis=(1,2)),
               'fixed':fixed.reshape(-1,6,8),'uniform_random_expectation':np.full(memory.shape,2/48),
               'gt_retrospective_best2':oracle.reshape(-1,6,8)}
    effects={k:(tile_delta*mask).reshape(16,4,-1).sum((1,2)) for k,mask in simulated.items()}
    denom=valid.reshape(16,4,-1).sum((1,2))
    samples=np.random.default_rng(7).integers(0,16,(4000,16))
    metrics={}
    for name,effect in effects.items():
        pair=effects['memory']-effect
        ci=np.quantile(100*pair[samples].sum(1)/denom[samples].sum(1),[.025,.975])
        metrics[name]={'ordinary_absrel_pct':float(100*(base.sum()+effect.sum())/denom.sum()),
                       'delta_pp_vs_coarse':float(100*effect.sum()/denom.sum()),
                       'memory_minus_route_delta_pct_ci95_16frame_groups':ci.tolist()}
    return dict(same_pass_coarse_equal=True,poses_equal=True,
                same_selected_proposal_max_relative_difference=max_rel,own_keyframe_scale=float(scale),
                ordinary_baseline_absrel_pct=float(100*base.sum()/denom.sum()),routes=metrics)


if __name__=='__main__':
    f=json.loads((REPORT/'residual_direction.json').read_text())['families']['post_dino']
    if 'frozen_alpha' in f:
        alpha=f['frozen_alpha']
        data={'office_frozen_alpha':alpha,'protocol':'Actual per-tile DINO proposals from a complete sweep '
              'with each tile independent. All ordinary outputs and the deployed route checked against genuine '
              'two-tile inference; random is the exact expectation. Oracle uses evaluation GT only.','scenes':{}}
        for split,scene in SCENES:
            row=replay(split,scene,alpha)
            if row is not None:
                data['scenes'][scene]=row
                print(scene,[round(r['delta_pp_vs_coarse'],6) for r in row['routes'].values()])
        path=REPORT/'post_sweep_controls.json'
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(data,indent=2)+'\n')
        tmp.replace(path)
