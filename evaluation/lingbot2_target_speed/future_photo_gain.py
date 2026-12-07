"""Can future RGB provide a training-free signed label for purchasing finer neural depth?"""
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
import torch
from torch.nn import functional as F

from common_keyframe_alignment import CLIPS,OUT,keyframe_reference,require_paired
from region_policy import _transport_detail,sampled,locations
from score_clip import sampled_pixels,registered_samples_for_image

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'baseline/lingbot-map-v2'))
from lingbot_map2.utils.load_fn import load_images


def to_tiles(field):
    return field.reshape(-1,6,6,8,8).transpose(0,1,3,2,4).reshape(-1,48,48)


def project(depth,k,ref_center,target_center):
    x,y=locations(depth.device)
    directions=torch.stack(((x-k[0,2])/k[0,0],(y-k[1,2])/k[1,1],torch.ones_like(x)))
    R=target_center[:3,:3].T@ref_center[:3,:3]
    t=target_center[:3,:3].T@(ref_center[:3,3]-target_center[:3,3])
    travel=(R@directions.flatten(1)).reshape_as(directions)*depth + t[:,None,None]
    target_z=travel[2]
    u=(travel[0]/target_z.clamp_min(1e-6)*k[0,0]+k[0,2])
    v=(travel[1]/target_z.clamp_min(1e-6)*k[1,1]+k[1,2])
    support=(u>=1)&(u<=510)&(v>=1)&(v<=286)&(target_z>0)
    return u,v,support


def costs(depth,k,ref_center,target_center,image,source_rgb):
    u,v,support=project(depth,k,ref_center,target_center)
    grid=torch.stack((2*u/511-1,2*v/287-1),dim=-1)[None]
    # Scale-invariant comparison: both proposals share current/future cameras and
    # the actual high-resolution RGB target. A clipped L1 limits photometric outliers.
    render=F.grid_sample(image[None],grid,mode='bilinear',padding_mode='border',align_corners=True)[0]
    residual=(render-source_rgb).abs().clamp(max=.25).mean(0)
    return residual,support


def parallax_diagnostic(split,seq):
    """How much can switching depth actually move the pixel tested by the verifier?"""
    meta,_,raw,_,_,_,_=keyframe_reference(split,seq)
    folder=OUT/split/'grid.mixed_320'/seq
    require_paired(folder,meta)
    poses=torch.from_numpy(np.load(folder/'poses.npy')).float()
    shifts={}
    with np.load(folder/'depth_samples.npz') as low,np.load(OUT/split/'native'/seq/'depth_samples.npz') as high:
        np.testing.assert_equal(low['ids'],high['ids'])
        ordinary=~np.isin(low['ids'],meta['commit_ids'])
        ids=low['ids'][ordinary]
        zs=(low['depth'][ordinary],high['depth'][ordinary])
        ks=low['intrinsics'][ordinary]
        for delta in (1,3,8,16):
            samples=[]
            for j,frame in enumerate(ids):
                if frame+delta>raw[-1]:
                    continue
                camera=poses[frame-raw[0]],poses[frame+delta-raw[0]]
                results=[project(torch.as_tensor(z[j]).float(),torch.as_tensor(ks[j]).float(),*camera) for z in zs]
                u,v,valid=results[0]
                uu,vv,also_valid=results[1]
                samples.append(torch.hypot(u-uu,v-vv)[valid&also_valid].numpy())
            pixels=np.concatenate(samples)
            shifts[str(delta)]=dict(pixel_offset_median=float(np.median(pixels)),pixel_offset_p90=float(np.percentile(pixels,90)),
                                    fraction_under_half_pixel=float((pixels<.5).mean()),evaluable_pixels=len(pixels))
    return dict(sequence=seq,shift_by_future_frame_offset=shifts)


def score_policy(gain,loss,count,signal,raw_ids,budget=5):
    order=np.argsort(-signal,axis=1,kind='stable')[:,:budget]
    chosen=np.take_along_axis(gain,order,axis=1).sum(1)
    random=budget/48*gain.sum(1)
    robust_cor=[]
    min_gt_cor=[]
    for values,truth,valid in zip(signal,gain,count):
        for mask,target in [(np.ones(48,dtype=bool),robust_cor),(valid>=24,min_gt_cor)]:
            if mask.sum()<3 or np.ptp(values[mask])==0 or np.ptp(truth[mask])==0:
                continue
            target.append(np.corrcoef(rankdata(values[mask]),rankdata(truth[mask]))[0,1])
    total=count.sum()
    positive=100*(chosen-random).sum()/total
    bins=(raw_ids-raw_ids.min())//16
    numerator=np.bincount(bins,weights=chosen-random)
    denominator=np.bincount(bins,weights=count.sum(1))
    bootstrap=np.random.default_rng(71289).integers(len(numerator),size=(2048,len(numerator)))
    den=denominator[bootstrap].sum(1)
    ci=100*numerator[bootstrap].sum(1)/np.maximum(den,1)
    return dict(absrel=float(100*(loss.sum()-chosen.sum())/total),advantage_vs_random_pp=float(positive),
                vs_random_block_ci95_pp=np.percentile(ci,[2.5,97.5]).tolist(),vs_random_winning_frames=int((chosen>random).sum()),
                framewise_mean_spearman=float(np.mean(robust_cor)),mean_spearman_tiles_gt50=float(np.mean(min_gt_cor)))


def audit(split,seq):
    name='grid.mixed_320'
    meta,man,raw,_,_,_,sim=keyframe_reference(split,seq)
    folder=OUT/split/name/seq
    require_paired(folder,meta)
    poses=torch.from_numpy(np.load(folder/'poses.npy')).float()
    with np.load(folder/'depth_samples.npz') as low,np.load(OUT/split/'native'/seq/'depth_samples.npz') as high:
        np.testing.assert_equal(low['ids'],high['ids'])
        keep=~np.isin(low['ids'],meta['commit_ids']) & (low['ids']+3<=raw[-1])
        ids=low['ids'][keep]
        low_z=low['depth'][keep]
        fine_z=high['depth'][keep]
        ks=low['intrinsics'][keep]
    @lru_cache(maxsize=12)
    def image(frame):
        return load_images([man['images'][frame]])[0,0]
    _,_,gtu,gtv=sampled_pixels()
    labels={name:[] for name in ['next_one','next_three','next_min']}
    loss,gain,counts,selection_marks=[],[],[],[]
    last_probe=None
    probes=[]
    causal={'probe_static':[],'probe_moved':[]}
    for j,f in enumerate(ids):
        f=int(f);k=torch.from_numpy(ks[j]).float()
        rgb=sampled(image(f));src=poses[f-raw[0]]
        lo=torch.from_numpy(low_z[j]).float()
        hi=torch.from_numpy(fine_z[j]).float()
        # On this dataset the two keyframe center gauges are already nearly identical.
        # Both depth fields are in the native stream gauge before GT-only evaluation.
        cost_low=[];cost_high=[]; common=[]
        for delta in (1,2,3):
            image2=image(f+delta);target=poses[f+delta-raw[0]]
            err0,mask0=costs(lo,k,src,target,image2,rgb)
            err1,mask1=costs(hi,k,src,target,image2,rgb)
            cost_low.append(err0);cost_high.append(err1);common.append(mask0&mask1)
        cost_low,cost_high,common=map(torch.stack,(cost_low,cost_high,common))
        difference=(cost_low-cost_high)*common
        mean=difference.sum(0)/common.sum(0).clamp_min(1)
        low_min=cost_low.masked_fill(~common,2).amin(0)
        high_min=cost_high.masked_fill(~common,2).amin(0)
        minimum=low_min-high_min
        labels['next_one'].append(difference[0].numpy())
        labels['next_three'].append(mean.numpy())
        labels['next_min'].append(minimum.numpy())
        if (f-raw[0])%32==5:
            last_probe=(f,mean,rgb)
            probes.append(f)
        elif last_probe is not None and last_probe[0]+3<=f:
            _,previous,old_rgb=last_probe
            moved=_transport_detail(rgb,old_rgb,[previous])[0]
            causal['probe_static'].append(previous.numpy());causal['probe_moved'].append(moved.numpy())
            selection_marks.append(j)
        gt=registered_samples_for_image(man['images'][f],gtu,gtv)
        valid=np.isfinite(gt)&(gt>0)
        errs=[]
        for z in (lo.numpy(),hi.numpy()):
            err=np.zeros_like(gt,dtype=float);err[valid]=np.abs(sim[0]*z[valid]-gt[valid])/gt[valid]
            errs.append(to_tiles(err).sum(-1)[0])
        gain.append(errs[0]-errs[1]);loss.append(errs[0]);counts.append(to_tiles(valid).sum(-1)[0])
    gain,loss,counts=map(np.stack,(gain,loss,counts))
    ranking={n:to_tiles(np.stack(v)).mean(-1) for n,v in labels.items()}
    def summarize(indices,scores):
        g,e,n=gain[indices],loss[indices],counts[indices];raw_ids=ids[indices];total=n.sum()
        result=dict(frames=len(g),valid_gt_pixels=int(total),low=float(100*e.sum()/total),full=float(100*(e-g).sum()/total),
                    random=float(100*(e.sum()-5/48*g.sum())/total))
        for label,signal in dict(**scores,gt_oracle=g).items():
            result[label]=score_policy(g,e,n,signal,raw_ids)
        return result
    hindsight=summarize(np.arange(len(ids)),ranking)
    indices=np.array(selection_marks)
    past=summarize(indices,{**{n:s[indices] for n,s in ranking.items()},**{n:to_tiles(np.stack(v)).mean(-1) for n,v in causal.items()}})
    return dict(sequence=seq,split=split,sampled_ordinary_ids=ids.tolist(),withheld_probe_ids=probes,hindsight=hindsight,past_probe_only=past,
                protocol='All warps use the same current coarse K for fixed intrinsics, same predicted coarse poses, bilinear true RGB + clipped L1 with common in-bounds target pixels. next_one/next_three/next_min observe future raw RGB and are noncausal at the producing frame. probe_static/probe_moved use only the last probe whose t+3 has arrived, and exclude all oracle GT/ordinary expensive outputs outside the sparse probes. Rankings are across 6x8 tiles using budget 5. Baseline/oracle scores use registered GT only for evaluation.')
    

if __name__=='__main__':
    import argparse
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--locked',action='store_true',help='Run the untouched Fire and Pumpkin clips.')
    args.add_argument('--parallax',action='store_true',help='Measure the image displacements of both depth hypotheses, without reading target images or GT depths.')
    options=args.parse_args()
    locked=options.locked
    torch.set_num_threads(1)
    scenes=(('region_new','7scenes/fire'),('region_new','7scenes/pumpkin')) if locked else CLIPS
    if options.parallax:
        scenes=(*CLIPS,('region_new','7scenes/fire'),('region_new','7scenes/pumpkin'))
        reports=[parallax_diagnostic(split,seq) for split,seq in scenes]
        filename='future_photo_parallax.json'
    else:
        reports=[audit(split,seq) for split,seq in scenes]
        filename='future_photo_gain_locked.json' if locked else 'future_photo_gain.json'
    path=OUT.parent/'lingbot2_neural_regions'/filename
    path.write_text(json.dumps(reports,indent=2,allow_nan=False)+'\n')
    print(path)
