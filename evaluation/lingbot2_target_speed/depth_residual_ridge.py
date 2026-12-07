"""Frozen, sensor-supervised low-rank readout for five routed coarse depth tiles."""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from depth_readout import apply_native, load_coefficients, pixel_features, readout
from map_gain_ridge import TRAIN,TRANSFER,FRESH,SPLITS,atomic,digest,route
from region_policy import Anchor, locations, sampled
from uniform_region_oracle import BRANCH, report, top_mask
from score import cloud_metrics,sim3,transform
from scipy.spatial.transform import Rotation
from score_clip import backproject,centroids,registered_samples_for_image,sampled_pixels
from lingbot_map2.utils.load_fn import load_images


MODEL=report.OUT/'depth_residual_ridge_model.json'
ROUTER=report.OUT/'map_gain_ridge_model.json'
NAMES=['relative_log_depth','relative_log_conf','smooth3_delta','smooth7_delta','guided_delta',
       'native_rgb_alias_depth_delta','bilateral_depth_delta','supported_anchor_delta','anchor_detail_delta',
       'supported_anchor_delta_low_conf','nearby_depth_spread','unsupported_fraction','luminance_detail']
DESIGN=dict(train=list(TRAIN),transfer=list(TRANSFER),fresh=list(FRESH),route='full_map, five of 48; unchanged across all variants',
            features=NAMES,regularization=.05,target='log(sensor_m / (coarse_z * own_keyframe_scale)), clipped at ±0.12',
            fit='equal weight per scene, ridge on standardized features from valid sensor pixels in the five selected tiles only; intercept unpenalized',
            controls=['no correction','selected tiles receive training intercept only'],
            application='Same archived aligned 36x64 samples in fit and score. Full-res bounded correction uses interpolation exact at the archived pixel centers.')


def causal_features(scene,router):
    seq='7scenes/'+scene
    folder=report.RAW/SPLITS[scene]/BRANCH/seq
    meta=report.read(folder/'meta.json')
    manifest=report.read(report.BASE/'data'/seq/'manifest.json')
    poses=np.load(folder/'poses.npy').astype(float)
    raw=np.asarray(meta['raw_ids'])
    ids,ranking,_=route(scene,router)
    blocks=top_mask(ranking['full_map'],5)
    mask=blocks.reshape(-1,6,8).repeat(6,1).repeat(8,2)
    records=[];seen=[]
    with np.load(folder/'depth_samples.npz') as ds:
        indices=ds['ids']
        zs,ks=ds['depth'].astype(float),ds['intrinsics']
        ordinary=~np.isin(indices,meta['commit_ids'])
        for j,f in enumerate(indices):
            rgb=load_images([manifest['images'][f]])[0,0]
            z=torch.from_numpy(ds['depth'][j]).float()
            conf=torch.from_numpy(ds['confidence'][j]).float()
            k=torch.from_numpy(ks[j]).float()
            pose=torch.from_numpy(poses[f-raw[0]]).float()
            if not ordinary[j]:
                anchor=Anchor(z,sampled(rgb),k,pose)
            else:
                records.append(pixel_features(rgb,z,conf,k,pose,anchor).numpy())
                seen.append(f)
    np.testing.assert_array_equal(ids,seen)
    return dict(seq=seq,raw=raw,poses=poses,meta=meta,manifest=manifest,ids=indices,ordinary=ordinary,
                mask=mask,blocks=blocks,zs=zs,ks=ks,features=np.stack(records))


def labels(d):
    gt=np.load(d['manifest']['gt'])[d['raw']]
    writes=np.isin(d['raw'],d['meta']['commit_ids'])
    s,r,t=sim3(d['poses'][writes,:3,3],gt[writes,:3,3])
    _,_,u,v=sampled_pixels()
    truth=np.stack([registered_samples_for_image(d['manifest']['images'][f],u,v) for f in d['ids']])
    return gt,s,r,t,truth


def fit():
    router=json.loads(ROUTER.read_text())
    xx=[];yy=[];ww=[];counts={}
    for scene in TRAIN:
        d=causal_features(scene,router)
        _,s,_,_,truth=labels(d)
        selected=d['mask'] & (truth[d['ordinary']]>0) & np.isfinite(truth[d['ordinary']])
        x=d['features'][selected].astype(float)
        y=np.log(truth[d['ordinary']][selected]/(s*d['zs'][d['ordinary']][selected])).clip(-.12,.12)
        counts[scene]=len(y);xx.append(x);yy.append(y);ww.append(np.full(len(y),1/(len(y)*len(TRAIN))))
    xx,yy,ww=map(np.concatenate,(xx,yy,ww))
    m=np.average(xx,weights=ww,axis=0)
    sd=np.sqrt(np.average((xx-m)**2,weights=ww,axis=0)).clip(1e-5)
    x=(xx-m)/sd
    constant=np.average(yy,weights=ww)
    w=np.linalg.solve(x.T@(ww[:,None]*x)+.05*np.eye(len(sd)),x.T@(ww*(yy-constant)))
    raw=w/sd
    return dict(design=DESIGN,selected_gt_pixels=counts,weights_raw=raw.tolist(),bias_raw=float(constant-m@raw),
                constant=float(constant),router_sha256=digest(ROUTER),source_sha256=digest(Path(__file__)))


def evaluate(scene,model):
    d=causal_features(scene,json.loads(ROUTER.read_text()))
    # The sensor data and reference poses first become available after masks and predictions.
    with torch.no_grad():
        w=torch.tensor(model['weights_raw'],dtype=torch.float32)
        field=(torch.from_numpy(d['features'])@w+model['bias_raw']).clamp(-.12,.12).numpy()
    gt,s,r,t,truth=labels(d)
    aligned=d['poses'].copy()
    aligned[:,:3,3]=transform(aligned[:,:3,3],s,r,t)
    aligned[:,:3,:3]=r@Rotation.from_matrix(aligned[:,:3,:3]).as_matrix()
    x,y,u,v=sampled_pixels()
    ok=np.isfinite(truth)&(truth>0)
    ordinary=d['ordinary']
    roi=d['mask']&ok[ordinary]
    per_frame=d['ids']-d['raw'][0]
    gt_k=np.array([[525.,0,320],[0,525.,240],[0,0,1.]])
    cloud_gt=centroids([backproject(u[g],v[g],truth[j,g],gt_k,gt[per_frame[j]]) for j,g in enumerate(ok)])
    results={}
    for key,residual in [('zero',0.),('constant',model['constant']),('trained',field)]:
        z=d['zs']*s
        z[ordinary]*=np.exp(np.where(d['mask'],residual,0.))
        err=np.zeros_like(truth)
        err[ok]=abs(z[ok]-truth[ok])/truth[ok]
        pc=centroids([backproject(x[g],y[g],z[j,g],d['ks'][j],aligned[per_frame[j]]) for j,g in enumerate(ok)])
        results[key]=dict(f1=cloud_metrics(pc,cloud_gt)['f1_05_percent'],absrel=100*err[ordinary].sum()/ok[ordinary].sum(),
                          selected_absrel=100*err[ordinary][roi].mean())
    return dict(scene=scene,ordinary_frames=int(ordinary.sum()),selected_valid_pixels=int(roi.sum()),
                masks=d['blocks'].nonzero()[1].reshape(-1,5).tolist(),results=results)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('fit','score'))
    p.add_argument('--scene',choices=TRANSFER+FRESH)
    args=p.parse_args()
    torch.set_num_threads(1)
    if args.mode=='fit':
        model=fit()
        atomic(MODEL,model)
        print('fitted',model['selected_gt_pixels'])
    else:
        model=json.loads(MODEL.read_text())
        assert model['source_sha256']==digest(Path(__file__)) and model['router_sha256']==digest(ROUTER)
        result=evaluate(args.scene,model)
        atomic(report.OUT/f'depth_residual_ridge_{args.scene}.json',result)
        print(args.scene,result['results'])
