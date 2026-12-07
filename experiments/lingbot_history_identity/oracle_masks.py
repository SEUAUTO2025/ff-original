"""Build offline, history-only RGB-D oracle interventions for LingBot's K/V pages."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'experiments/lingbot_motion_pilot'))
sys.path.insert(0, str(ROOT/'experiments/surface_budget'))
sys.path.insert(0, str(ROOT/'baseline/lingbot-map-v2'))
from data_geometry import GeometrySequence, K_7SCENES_RGB, T_RGB_FROM_DEPTH
from geometry_labels import visibility
from lingbot_map2.utils.load_fn import uniform_keyframe_ids

OUT = ROOT/'outputs/lingbot_history_identity/masks'
START = {'chess_seq-03':400, 'redkitchen_seq-03':384, 'office':256}
CELLS=np.arange(576).reshape(9,2,16,2).transpose(0,2,1,3).reshape(144,4)
Y, X = np.indices((18,32)).reshape(2,-1)*16+7.5
UV = np.stack([X,Y,np.ones_like(X)],axis=-1)


def center_depth(depth):
    # A physical patch center is half-integral. Use the 4x4 nearest pixel centers
    # symmetrically about it, requiring a locally unambiguous registered surface.
    ix, iy = np.floor(X).astype(int), np.floor(Y).astype(int)
    samples=np.stack([depth[iy+dy,ix+dx] for dy in (-1,0,1,2) for dx in (-1,0,1,2)],axis=1)
    positive=samples>0
    n=positive.sum(1)
    ordered=np.sort(np.where(positive,samples,np.inf),axis=1)
    ii=np.arange(len(n))
    median=(ordered[ii,np.maximum(n-1,0)//2]+ordered[ii,n//2])/2
    median=np.where(n>0,median,0.)
    spread=np.where(n>0,ordered[ii,np.maximum(n-1,0)],0.)-np.where(n>0,ordered[:,0],0.)
    valid=(n>=8)&(spread<=2*(.03+.015*median))
    return median,valid


def supported_by_history(frame, references):
    depth,valid=center_depth(frame.depth)
    xyz=(UV@np.linalg.inv(frame.K).T)*depth[:,None]
    world=xyz@frame.c2w[:3,:3].T+frame.c2w[:3,3]
    local=world-frame.c2w[:3,3]
    local/=np.maximum(np.linalg.norm(local,axis=1,keepdims=True),1.e-8)
    lower=np.zeros(576)
    unknown=np.zeros(576,int)
    upper_slack=np.zeros(576)
    for rd,rk,invpose,cam in references:
        seen,off,occluded=visibility(xyz,valid,rk,invpose@frame.c2w,rd)
        direction=world-cam
        direction/=np.maximum(np.linalg.norm(direction,axis=1,keepdims=True),1.e-8)
        angle=np.degrees(np.arccos(np.clip((local*direction).sum(axis=1),-1,1)))
        weight=np.exp(-.5*(angle/4.)**2)
        lower+=np.where(seen,weight,0.)
        # Unknown history can contribute at most its geometric angular weight.
        unclear=valid & ~(seen|occluded|off)
        unknown+=unclear
        upper_slack+=np.where(unclear,weight,0.)
    return depth, valid, lower, lower+upper_slack, unknown


def paired_choices(depth, valid, lower, upper, unknown, total, priority, shuffle_order):
    # Ties in candidate eligibility depend on depth and fixed random ranks only.
    # The comparison uses disjoint conservative support intervals and equal sensor validity.
    default=CELLS[np.arange(144),priority[:,0]]
    result=np.tile(default,(3,1))
    changed=np.zeros(144,bool)
    for t,cell in enumerate(CELLS):
        order=cell[priority[t]]
        eligible=order[valid[order] & (unknown[order] <= .4*total)]
        best=[]
        for pivot in eligible:
            d=depth[pivot]
            group=eligible[(depth[eligible]>=d)&(depth[eligible]<=d*1.15)]
            if len(group)>len(best):
                best=group
        if len(best)<2:
            continue
        unique=best[np.argmin(upper[best])]
        redundant=best[np.argmax(lower[best])]
        if lower[redundant] - upper[unique] < .5:
            continue
        # Keep the permutation fixed per cell through time, preserving rank
        # persistence under invariant geometry. Permute only the eligible cohort.
        shift=shuffle_order[t][np.isin(shuffle_order[t],np.flatnonzero(np.isin(order,best)))]
        shuffle_candidate=order[shift[np.flatnonzero(best == unique)[0]]]
        result[:,t]=(unique,redundant,shuffle_candidate)
        changed[t]=True
    return result,changed


def run(name):
    start=START[name]
    base=(ROOT/'evaluation/lingbot2_vs_abot_20261130' if name=='office'
          else ROOT/'outputs/lingbot_pruning_guided/inputs')
    mf=base/'data/7scenes'/name/'manifest.json'
    shared=json.loads(mf.read_text())
    seq=GeometrySequence('7scenes/'+name,tuple(map(Path,shared['images'])),
                         np.load(shared['gt'])@np.linalg.inv(T_RGB_FROM_DEPTH),
                         K_7SCENES_RGB.copy(),(480,640),shared['frames'])
    keys=set(uniform_keyframe_ids(seq.nominal_length,prefix=8))
    ids=np.array([rid for rid in range(start-64,start+192) if rid<start-64+8 or rid in keys],np.int32)
    seed=1217+int.from_bytes(hashlib.sha256(name.encode()).digest()[:4],'little')
    rng=np.random.default_rng(seed)
    priorities=np.array([rng.permutation(4) for _ in CELLS])
    shuffle=np.array([rng.permutation(4) for _ in CELLS])
    choices=[]; changes=[]; differs=[]; depths=[]; bounds=[]; histories=[]; refs=[]
    for i,rid in enumerate(ids):
        f=seq.frame(int(rid))
        active=refs[:8]+refs[max(8,len(refs)-64):]
        z,valid,lo,hi,unc=supported_by_history(f,active)
        result,chg=paired_choices(z,valid,lo,hi,unc,len(active),priorities,shuffle) if i>=8 else (
                np.tile(CELLS[np.arange(144),priorities[:,0]],(3,1)),np.zeros(144,bool))
        choices.append(result);changes.append(chg);differs.append(result[0]!=result[2]);histories.append(len(active))
        depths.append(z[result]); bounds.append(np.stack([lo[result],hi[result]],axis=-1))
        refs.append((f.depth,f.K,np.linalg.inv(f.c2w),f.c2w[:3,3]))
    choices=np.stack(choices).astype(np.int32)
    changes=np.stack(changes); depths=np.stack(depths); bounds=np.stack(bounds)
    for i in range(3):
        assert (choices[:,i,:,None]==CELLS).any(axis=-1).all()
    for i in (1,2):
        assert np.array_equal(choices[:,0][~changes],choices[:,i][~changes])
    def stats(selected):
        selected=np.asarray(selected); changed=changes[selected]; n=int(changed.sum())
        summary={'pages':int(selected.sum()),'cells':int(changed.size),'changed_cells':n,
                 'changed_fraction':n/changed.size}
        if n:
            v=bounds[selected].transpose(0,2,1,3)[changed]
            d=depths[selected].transpose(0,2,1)[changed]
            summary.update(mean_support_lower_by_arm=v[:,:,0].mean(0).tolist(),
                           mean_support_upper_by_arm=v[:,:,1].mean(0).tolist(),
                           mean_depth_m_by_arm=d.mean(0).tolist(),
                           min_certified_support_gap=float((v[:,1,0]-v[:,0,1]).min()),
                           mean_certified_support_gap=float((v[:,1,0]-v[:,0,1]).mean()),
                           max_matched_depth_ratio=float((d.max(1)/d.min(1)).max()),
                           shuffle_differs_from_unique_fraction=float(np.stack(differs)[selected][changed].mean()))
        return summary
    OUT.mkdir(parents=True,exist_ok=True)
    dest=OUT/f'{name}.npz'
    temp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(temp,ids=ids,unique=choices[:,0],redundant=choices[:,1],shuffle=choices[:,2],
                        intervention=changes)
    temp.replace(dest)
    summary={'scene':name,'seed':seed,'start':start,'warm':64,'length':192,'first_id':int(ids[0]),
             'last_id':int(ids[-1]),'submitted_pages':len(ids),'arm_order':['unique','redundant','shuffle'],
             'mean_history_references_scored':float(np.mean(np.array(histories)[ids>=start])),
             'after_init':stats(np.arange(len(ids))>=8),'scored':stats(ids>=start),
             'mask_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'manifest':str(mf)}
    dest.with_suffix('.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=START)
    run(p.parse_args().scene)
