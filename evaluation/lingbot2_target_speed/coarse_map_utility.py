"""Frozen causal map novelty computed entirely from the current/previous coarse stream."""
from collections import deque
import json

import numpy as np
import torch
from torch.nn import functional as F

from uniform_region_oracle import BRANCH, SCENES, load_branch, report, top_mask, tile_sum
from region_policy import Anchor, locations, sampled, tile_mean
from score import cloud_metrics
from score_clip import backproject, centroids, sampled_pixels
from lingbot_map2.utils.load_fn import load_images


RECIPE = ('Last 3 archived coarse keys. For each ray, take max visible support = '
          'exp(-abs(log projected/stored depth)/0.06 - RGB_L1/0.17) × ((1+cos(view angle))/2)^16. '
          'Tile priority = mean((1-support)*(0.5+0.5*clamp(log-depth gradient magnitude/0.08,0,1))) '
          '× (0.75+0.25*gradient orientation diversity). Diversity is twice the least eigenvalue '
          'of the 2D unit-gradient tensor normalized by its trace. Fixed before all scores.')


def map_score(current_depth, rgb, k, pose, bank):
    x,y=locations(current_depth.device)
    rays=torch.stack(((x-k[0,2])/k[0,0],(y-k[1,2])/k[1,1],torch.ones_like(x))).reshape(3,-1)
    src_xyz=rays*current_depth.reshape(1,-1)
    world_vectors=pose[:3,:3]@src_xyz
    src_direction=F.normalize(world_vectors,dim=0)
    repeated=torch.zeros_like(current_depth)
    for ref in bank:
        vectors=world_vectors+(pose[:3,3]-ref.pose[:3,3])[:,None]
        xyz=(ref.pose[:3,:3].T@vectors).reshape(3,*x.shape)
        rz=xyz[2]
        u=(xyz[0]/rz.clamp_min(1e-6)*ref.K[0,0]+ref.K[0,2]-4)/8
        v=(xyz[1]/rz.clamp_min(1e-6)*ref.K[1,1]+ref.K[1,2]-4)/8
        inside=(rz>0)&(u>=0)&(u<=63)&(v>=0)&(v<=35)
        grid=torch.stack((u/63*2-1,v/35*2-1),dim=-1)[None]
        stored=F.grid_sample(torch.cat((ref.depth[None],ref.rgb))[None],grid,
                             align_corners=True,padding_mode='border')[0]
        geom=(rz.clamp_min(1e-6).log()-stored[0].clamp_min(1e-6).log()).abs()
        rgb_error=(rgb-stored[1:]).abs().mean(0)
        cosine=(src_direction*F.normalize(vectors,dim=0)).sum(0).reshape_as(x)
        # Historical support is strongest for a consistent surface previously seen
        # along the same ray direction. A new direction counts as partial novelty.
        support=inside*torch.exp(-geom/.06-rgb_error/.17)*((1+cosine.clamp(-1,1))/2).pow(16)
        repeated=torch.maximum(repeated,support)
    z=current_depth.clamp_min(1e-6).log()
    gx=F.pad((z[:,1:]-z[:,:-1]),(0,1))
    gy=F.pad((z[1:]-z[:-1]),(0,0,0,1))
    mag=torch.hypot(gx,gy)
    edge=(mag/.08).clamp(max=1)
    nx=gx/mag.clamp_min(1e-6)
    ny=gy/mag.clamp_min(1e-6)
    xx=tile_mean(edge*nx.square())
    yy=tile_mean(edge*ny.square())
    xy=tile_mean(edge*nx*ny)
    trace=xx+yy
    diversity=(1-torch.sqrt((xx-yy).square()+4*xy.square())/trace.clamp_min(1e-7)).clamp(0,1)
    return tile_mean((1-repeated)*(.5+.5*edge))*(.75+.25*diversity)


def evaluate(seq):
    meta,manifest,raw,gt=report.clip_data(seq)
    ids,offsets,truth,ordinary=report.depth_grid(seq)
    c=load_branch(seq,BRANCH,meta,gt,ids)
    fine=load_branch(seq,'native',meta,gt,ids)
    ref_report=json.loads((report.OUT/f"uniform_region_oracle_{seq.split('/')[1]}.json").read_text())
    bank=deque(maxlen=3)
    scores=[]
    for j,f in enumerate(ids):
        rgb=sampled(load_images([manifest['images'][f]])[0,0])
        depth=torch.from_numpy(c['depth'][j]).float()
        pose=torch.from_numpy(c['poses'][f-raw[0]]).float()
        k=torch.from_numpy(c['ks'][j]).float()
        if not ordinary[j]:
            bank.append(Anchor(depth,rgb,k,pose))
        else:
            scores.append(map_score(depth,rgb,k,pose,bank).numpy())
    scores=np.stack(scores)
    valid=np.isfinite(truth)&(truth>0)
    losses=[]
    for z in (c['metric'],fine['metric']):
        err=np.zeros_like(truth)
        err[valid]=abs(z[valid]-truth[valid])/truth[valid]
        losses.append(tile_sum(err[ordinary]))
    gain=losses[0]-losses[1]
    n=valid[ordinary].sum()
    x,y,_,_=sampled_pixels()
    def f1(mask):
        pix=mask.reshape(-1,6,8).repeat(6,axis=1).repeat(8,axis=2)
        z=c['metric'].copy()
        z[ordinary]=np.where(pix,fine['metric'][ordinary],z[ordinary])
        points=[backproject(x[valid[j]],y[valid[j]],z[j,valid[j]],c['ks'][j],c['aligned'][offset]) for j,offset in enumerate(offsets)]
        return cloud_metrics(centroids(points),report.reference_cloud(seq))['f1_05_percent']
    result=dict(sequence=seq,rule=RECIPE,source=BRANCH,archived_ages=ref_report['ordinary_to_archived_ref_age'],
                baseline_f1=ref_report['coarse_report_f1_05'],budgets={})
    for budget in (2,5):
        base=ref_report['budget'][str(budget)]
        mask=top_mask(scores,budget)
        rng=np.random.default_rng(16321)
        index=np.arange(len(mask))
        shuffle=[f1(mask[(index+i)%len(index)]) for i in rng.permutation(np.arange(1,len(index)))[:4]]
        absrel=100*(losses[0].sum()-(gain*mask).sum())/n
        result['budgets'][str(budget)]=dict(map_f1=f1(mask),random_f1=base['f1_05']['random_mean'],
             memory_f1=base['f1_05']['memory'],map_time_shuffle_f1_mean=float(np.mean(shuffle)),map_time_shuffle_f1_values=shuffle,
             map_absrel=absrel,random_absrel=base['random_expected'],memory_absrel=base['memory'])
    return result


if __name__=='__main__':
    torch.set_num_threads(1)
    for split,seq in SCENES:
        report.CLIPS[seq]=split
    out=[]
    for _,seq in SCENES:
        out.append(evaluate(seq))
        print(seq,out[-1]['budgets'],flush=True)
    path=report.OUT/'coarse_map_utility.json'
    path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
