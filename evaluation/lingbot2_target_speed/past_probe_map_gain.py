"""Estimate a region's signed map gain from completed dual-resolution probes, without GT."""
from collections import deque
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from uniform_region_oracle import BRANCH, SCENES, load_branch, report, top_mask
from score import cloud_metrics, sim3
from score_clip import backproject, centroids, sampled_pixels


GRID = ((np.arange(36)[:, None] // 6)*8 + np.arange(64)[None, :]//8).ravel()
X, Y, _, _ = [v.ravel() for v in sampled_pixels()]
POLICY = ('A paired coarse/fine probe is available at each archived key. Its fine depth is converted into coarse '
          'units with Sim(3) from strictly earlier paired camera centers (minimum 4). Until then the median '
          'coarse/fine same-view depth ratio is used. Reference is the preceding three paired fine surfaces '
          'reprojected with coarse cameras and the current causal scale, excluding the tested probe. For each of '
          '48 blocks, replace only that block and compute signed change of two-sided point coverage F1, using '
          'a radius 0.025 × median low probe depth. Store each block price on its coarse surface. An ordinary '
          'frame queries current coarse world points against the three most recent priced probes, Gaussian '
          'surface distance bandwidth 0.05 × median current coarse depth, weights halving with probe age. No '
          'same-frame high output, fine future, GT scale, sensor depth or official cloud supports the decision. '
          'The first unpriced frame group ranks uniformly with fixed seed, and all budgets share the ordering. '
          'Evaluation uses each branch’s own fixed keyframe scale and keeps the coarse cameras for all substitutions. '
          'Fine probes are assumed paid; this archive diagnostic does not measure the true cost of a dual stream.')


def points(depth, intrinsics, pose):
    return backproject(X,Y,depth.ravel(),intrinsics,pose)


def hits_with_neighbors(tree, pts, tau):
    hit=(tree.query(pts,workers=1)[0]<tau).sum()
    rows=tree.query_ball_point(pts,tau,return_sorted=False)
    neighbors=np.concatenate([np.asarray(row,dtype=np.int64) for row in rows]) if len(pts) else np.empty(0,int)
    return int(hit),neighbors


def probe_price(base, alt, reference, radius):
    ref_tree=cKDTree(reference)
    # Marginal change after substituting the tile while all other samples remain coarse.
    cover=cKDTree(base).query_ball_point(reference,radius,return_length=True)
    n_cov=(cover>0).sum()
    total_hit=(ref_tree.query(base,workers=1)[0]<radius).sum()
    def f1(hits,covered):
        p,r=hits/len(base),covered/len(reference)
        return 2*p*r/(p+r) if p+r>0 else 0.
    base_f1=f1(total_hit,n_cov)
    prices=np.zeros(48)
    for tile in range(48):
        take=GRID==tile
        prev,old=hits_with_neighbors(ref_tree,base[take],radius)
        new,add=hits_with_neighbors(ref_tree,alt[take],radius)
        ids, inv=np.unique(np.concatenate((old,add)),return_inverse=True)
        dc=np.bincount(inv[len(old):],minlength=len(ids))-np.bincount(inv[:len(old)],minlength=len(ids))
        delta_cov=np.count_nonzero(cover[ids]+dc)-np.count_nonzero(cover[ids])
        prices[tile]=100*(f1(total_hit+new-prev,n_cov+delta_cov)-base_f1)
    return prices


def causal_router(ids, ordinary, coarse_z, coarse_ks, coarse_poses, fine_probes):
    """fine_probes holds only already purchasable probe observations. GT-free interface."""
    history=deque(maxlen=3)
    prices=deque(maxlen=3)
    previous_c=[]
    previous_f=[]
    routing=[]
    repeats=[]
    observations=[]
    rng=np.random.default_rng(93251)
    for i,frame in enumerate(ids):
        low,k,pose=coarse_z[i],coarse_ks[i],coarse_poses[i]
        base=points(low,k,pose)
        depth0=float(np.median(low))
        if not ordinary[i]:
            fine_z,fine_pose=fine_probes[int(frame)]
            scale=None
            if len(previous_c)>=4:
                try:
                    scale=sim3(np.array(previous_f),np.array(previous_c))[0]
                except ValueError:
                    pass
            fallback=scale is None or not np.isfinite(scale) or scale<=0
            if fallback:
                scale=float(np.median(low/fine_z))
            row=dict(frame=int(frame),relative_scale=float(scale),early_median=fallback,reference_ids=[a[0] for a in history])
            if history:
                reference=np.concatenate([points(z*scale,pk,pc) for _,z,pk,pc in history])
                alt=points(fine_z*scale,k,pose)
                price=probe_price(base,alt,reference,.025*depth0)
                row.update(positive_tiles=int((price>0).sum()),negative_tiles=int((price<0).sum()))
                prices.append((cKDTree(base),price))
            observations.append(row)
            previous_c.append(pose[:3,3])
            previous_f.append(fine_pose[:3,3])
            history.append((int(frame),fine_z,k,pose))
            continue
        # Holes get zero expected signed benefit. The Gaussian support goes to zero
        # away from surfaces observed at an old paid probe; tied scores are randomized.
        prior=np.zeros(len(base))
        denom=0.
        image=np.zeros(48)
        for age,(tree,price) in enumerate(reversed(prices)):
            distance,matched=tree.query(base,workers=1)
            weight=2.**(-age)
            transport=np.exp(-.5*(distance/(.05*depth0))**2)
            prior+=weight*transport*price[GRID[matched]]
            image+=weight*price
            denom+=weight
        score=np.bincount(GRID,weights=prior,minlength=48)/(48*max(denom,1))
        jitter=rng.random(48)*1.e-12
        routing.append(score+jitter)
        repeats.append(image/max(denom,1)+jitter)
    return np.stack(routing),np.stack(repeats),observations


def evaluate(seq):
    meta,_,_,gt=report.clip_data(seq)
    ids,offsets,truth,ordinary=report.depth_grid(seq)
    low=load_branch(seq,BRANCH,meta,gt,ids)
    high=load_branch(seq,'native',meta,gt,ids)
    purchase={int(ids[i]):(high['depth'][i],high['poses'][offsets[i]]) for i in np.flatnonzero(~ordinary)}
    score,unwarped,probes=causal_router(ids,ordinary,low['depth'],low['ks'],low['poses'][offsets],purchase)
    ref=json.loads((report.OUT/f"uniform_region_oracle_{seq.split('/')[1]}.json").read_text())
    now=json.loads((report.OUT/f"map_utility_{seq.split('/')[1]}.json").read_text())
    truth_valid=np.isfinite(truth)&(truth>0)
    x,y,_,_=sampled_pixels()
    def f1(mask):
        pix=mask.reshape(-1,6,8).repeat(6,axis=1).repeat(8,axis=2)
        z=low['metric'].copy()
        z[ordinary]=np.where(pix,high['metric'][ordinary],z[ordinary])
        pred=[backproject(x[g],y[g],z[j,g],low['ks'][j],low['aligned'][offsets[j]]) for j,g in enumerate(truth_valid)]
        return cloud_metrics(centroids(pred),report.reference_cloud(seq))['f1_05_percent']
    result=dict(sequence=seq,budgets={},raw_frames=len(meta['raw_ids']),sampled_read_frames=int(ordinary.sum()),
                archive_probe_ids=list(purchase),n_priced_probes=len(purchase)-1,probes=probes,method=POLICY)
    for budget in (2,5):
        idx=np.arange(len(score))
        mask=top_mask(score,budget)
        order=np.random.default_rng(16321).permutation(np.arange(1,len(idx)))[:4]
        time_shuffle=[f1(mask[(idx+shift)%len(idx)]) for shift in order]
        existing=ref['budget'][str(budget)]['f1_05']
        row=dict(f1=f1(mask), unwarped_f1=f1(top_mask(unwarped,budget)), random_mean=existing['random_mean'],
                 shuffled_mean=float(np.mean(time_shuffle)),shuffled_samples=time_shuffle,
                 random_samples=existing['random_realizations'],past_coarse_mismatch=existing['memory'],
                 retrospective_gt_map=now['budgets'][str(budget)]['gt_map']['f1'])
        row['gain_over_random']=row['f1']-row['random_mean']
        row['gain_over_shuffled']=row['f1']-row['shuffled_mean']
        result['budgets'][budget]=row
    return result


if __name__=='__main__':
    for split,seq in SCENES:
        report.CLIPS[seq]=split
    out=[]
    for _,seq in SCENES:
        row=evaluate(seq)
        out.append(row)
        print(seq,[(k,round(v['gain_over_random'],3),round(v['gain_over_shuffled'],3)) for k,v in row['budgets'].items()],flush=True)
    target=report.OUT/'past_probe_map_gain.json'
    tmp=target.with_suffix('.tmp')
    tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    tmp.replace(target)
