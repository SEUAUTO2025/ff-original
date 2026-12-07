"""Rank read-frame tiles using only deployed neural outputs, RGB and previously committed depth."""
from dataclasses import dataclass
from functools import lru_cache

import torch
from torch.nn import functional as F


ROWS, COLS = 6, 8
GRID_H, GRID_W = 36, 64
IMAGE_H, IMAGE_W = 288, 512


def sampled(field):
    field = field.squeeze()
    if field.shape[-2:] == (IMAGE_H, IMAGE_W):
        return field[..., 4::8, 4::8].float()
    if field.shape[-2:] != (GRID_H, GRID_W):
        raise ValueError('Supply a native 288x512 image or an aligned 36x64 sampled field.')
    return field.float()


def tile_mean(field):
    return field.reshape(ROWS, GRID_H // ROWS, COLS, GRID_W // COLS).mean((1,3)).reshape(-1)


def spatial_variation(field):
    horizontal = F.pad((field[...,1:]-field[...,:-1]).abs(), (0,1))
    vertical = F.pad((field[...,1:,:]-field[...,:-1,:]).abs(), (0,0,0,1))
    return (horizontal + vertical) * .5


@dataclass
class Anchor:
    depth: torch.Tensor
    rgb: torch.Tensor
    K: torch.Tensor
    pose: torch.Tensor


@lru_cache(maxsize=16)
def locations(device):
    y,x=torch.meshgrid(torch.arange(4,IMAGE_H,8,device=device,dtype=torch.float32),
                       torch.arange(4,IMAGE_W,8,device=device,dtype=torch.float32),indexing='ij')
    return x,y


def anchor_mismatch(rgb, depth, pose, anchor, *, pixelwise=False):
    # Use the last committed focal length as a stable camera calibration. Current and
    # reference coordinates use native image pixels, depth stays in the model gauge.
    k=anchor.K.reshape(3,3).float()
    x,y=locations(depth.device)
    point=torch.stack(((x-k[0,2])/k[0,0]*depth,(y-k[1,2])/k[1,1]*depth,depth))
    old=anchor.pose.reshape(4,4).float()
    cur=pose.reshape(4,4).float()
    world_direction=cur[:3,:3]@point.flatten(1)+(cur[:3,3]-old[:3,3])[:,None]
    p=(old[:3,:3].T@world_direction).reshape_as(point)
    z=p[2].clamp_min(1e-6)
    u=(k[0,0]*p[0]/z+k[0,2]-4)/8
    v=(k[1,1]*p[1]/z+k[1,2]-4)/8
    grid=torch.stack((2*u/(GRID_W-1)-1,2*v/(GRID_H-1)-1),dim=-1)
    fields=torch.cat((sampled(anchor.depth)[None], sampled(anchor.rgb)),dim=0)
    reference=F.grid_sample(fields[None],grid[None],mode='bilinear',align_corners=True,padding_mode='border')[0]
    visible=(u>=0)&(v>=0)&(u<=GRID_W-1)&(v<=GRID_H-1)&(p[2]>0)
    log_difference=(torch.log(reference[0].clamp_min(1e-6))-torch.log(z)).abs().clamp(max=.35)
    color_difference=(reference[1:]-rgb).abs().mean(0)
    support=torch.exp(-3*color_difference)*visible
    if pixelwise:
        return log_difference, support
    return tile_mean(log_difference*support)


def predict_pose(previous, last, ratio):
    """Extrapolate a single causal step using two full-resolution camera poses."""
    previous=previous.reshape(4,4).float()
    last=last.reshape(4,4).float()
    relative=previous[:3,:3].T@last[:3,:3]
    # Rodrigues in stable unit-quaternion form; successive read steps are short.
    axis=torch.stack((relative[2,1]-relative[1,2], relative[0,2]-relative[2,0],
                      relative[1,0]-relative[0,1]))*.5
    sine=axis.norm()
    cosine=(torch.trace(relative)-1)*.5
    angle=torch.atan2(sine,cosine)*ratio
    x,y,z=axis/sine.clamp_min(1e-7)
    zero=torch.zeros_like(x)
    skew=torch.stack((zero,-z,y,z,zero,-x,-y,x,zero)).reshape(3,3)
    rot=torch.eye(3,device=axis.device)+torch.sin(angle)*skew+(1-torch.cos(angle))*(skew@skew)
    predicted=last.clone()
    predicted[:3,:3]=last[:3,:3]@rot
    predicted[:3,3]=last[:3,3]+ratio*(last[:3,3]-previous[:3,3])
    return predicted


def projected_scores(rgb, anchor, predicted_pose):
    """Move full-resolution geometry into the predicted view before the current read."""
    z0=sampled(anchor.depth)
    k=anchor.K.reshape(3,3)
    x,y=locations(z0.device)
    ref=anchor.pose.reshape(4,4)
    dst=predicted_pose.reshape(4,4)
    xyz=torch.stack(((x-k[0,2])/k[0,0]*z0,(y-k[1,2])/k[1,1]*z0,z0)).flatten(1)
    points=dst[:3,:3].T@(ref[:3,:3]@xyz+(ref[:3,3]-dst[:3,3])[:,None])
    z=points[2]
    u=((points[0]/z.clamp_min(1e-6)*k[0,0]+k[0,2]-4)/8).round().long()
    v=((points[1]/z.clamp_min(1e-6)*k[1,1]+k[1,2]-4)/8).round().long()
    n=GRID_H*GRID_W
    inside=(u>=0)&(u<GRID_W)&(v>=0)&(v<GRID_H)&(z>0)
    ids=(u+v*GRID_W).clamp(0,n-1)
    zbuf=torch.full_like(z,1e8)
    zbuf.scatter_reduce_(0,ids,torch.where(inside,z,1e8),'amin')
    front=(inside & (z<=1.02*zbuf[ids])).float()
    count=torch.zeros_like(z).scatter_add_(0,ids,front)
    rgb_new=sampled(rgb).flatten(1)
    error=(sampled(anchor.rgb).flatten(1)-rgb_new[:,ids]).abs().mean(0)
    contour=spatial_variation(z0.clamp_min(1e-6).log()).flatten()
    def pool(signal):
        out=torch.zeros_like(z).scatter_add_(0,ids,front*signal)/count.clamp_min(1)
        return tile_mean(out.reshape(GRID_H,GRID_W))
    coverage=tile_mean((count.reshape(GRID_H,GRID_W)>0).float())
    residual=pool(error)
    gradient=pool(contour)
    return {'pre_projection_detail':gradient,'pre_projection_novelty':1-coverage,
            'pre_projection_residual':residual,
            'pre_projection_valid_detail':pool(contour*torch.exp(-3*error)),
            'pre_projection_unstable_detail':pool(contour*(1+3*error))}


def percentile_rank(values):
    return values.argsort(stable=True).argsort().float()/(values.numel()-1)


def _transport_detail(rgb, prior_rgb, past_fields):
    # For a 36x64 decision map, allow a one-cell shift (8 native pixels) plus
    # stationarity. This moves a scalar prior only and never generates a task output.
    gray=rgb.mean(0,keepdim=True)[None]
    old=prior_rgb.mean(0,keepdim=True)[None]
    old_padded=F.pad(old,(1,1,1,1),mode='replicate')
    distances=F.unfold(old_padded,3).view(1,9,GRID_H,GRID_W)-gray
    costs=F.avg_pool2d(distances.square(),3,stride=1,padding=1,count_include_pad=False)[0]
    weights=torch.softmax(-costs/.0036,dim=0)
    fields=torch.stack(past_fields)
    patches=F.unfold(F.pad(fields[None],(1,1,1,1),mode='replicate'),3)
    patches=patches.reshape(len(past_fields),9,GRID_H,GRID_W)
    return (patches*weights).sum(1)


def pre_scores(rgb, anchor_depth=None, anchor_rgb=None, anchor_conf=None, region_prior=None,
               *, compute_transport=True):
    rgb=sampled(rgb)
    detail=tile_mean(spatial_variation(rgb).mean(0))
    _,y=locations(detail.device)
    grid=tile_mean(1-(y-144).abs()/144)
    x,_=locations(detail.device)
    grid=grid+tile_mean(1-(x-256).abs()/256)
    scores={'pre_rgb':detail, 'pre_center':grid}
    if region_prior is not None:
        scores['paired_prior']=region_prior.float().reshape(-1)
    if anchor_depth is None:
        return scores
    z=sampled(anchor_depth).clamp_min(1e-6).log()
    coarse=F.interpolate(z[None,None],(11,20),mode='area')
    reconstructed=F.interpolate(coarse,z.shape,mode='bilinear',align_corners=False)[0,0]
    alias=(reconstructed-z).abs()
    slope=spatial_variation(z)
    scores['pre_anchor_detail']=tile_mean(slope)
    scores['pre_anchor_alias']=tile_mean(alias)
    if anchor_conf is not None:
        scores['pre_anchor_conf']=-tile_mean(sampled(anchor_conf))
    if anchor_rgb is not None and compute_transport:
        moved=_transport_detail(rgb,sampled(anchor_rgb),[slope,alias])
        scores['pre_moved_detail']=tile_mean(moved[0])
        scores['pre_moved_alias']=tile_mean(moved[1])
    if region_prior is not None:
        scores['paired_and_alias']=percentile_rank(scores['paired_prior'])+percentile_rank(scores['pre_anchor_alias'])
    return scores


def preselect_tiles(rgb,anchor_depth=None,anchor_rgb=None,anchor_conf=None,budget=5,
                    *,policy='pre_anchor_alias',region_prior=None):
    """Select tile ids *before* current-frame inference. Inputs in native 512x288 coords."""
    if not 0<=budget<=ROWS*COLS:
        raise ValueError('budget must be between 0 and 48')
    if anchor_depth is None and policy.startswith(('pre_anchor', 'pre_moved')):
        policy='pre_rgb'
    if policy=='pre_moved_detail' and anchor_rgb is not None:
        rgb_small=sampled(rgb)
        slope=spatial_variation(sampled(anchor_depth).clamp_min(1e-6).log())
        moved=_transport_detail(rgb_small,sampled(anchor_rgb),[slope])
        chosen_scores=tile_mean(moved[0])
    elif policy=='pre_anchor_alias':
        z=sampled(anchor_depth).clamp_min(1e-6).log()
        coarse=F.interpolate(z[None,None],(11,20),mode='area')
        approximation=F.interpolate(coarse,z.shape,mode='bilinear',align_corners=False)[0,0]
        chosen_scores=tile_mean((approximation-z).abs())
    elif policy=='paired_prior' and region_prior is not None:
        chosen_scores=region_prior.reshape(-1).float()
    else:
        scores=pre_scores(rgb,anchor_depth,anchor_rgb,anchor_conf,region_prior,
                          compute_transport=policy.startswith('pre_moved'))
        if policy not in scores:
            raise ValueError(f'Cannot compute {policy} from supplied pre-read inputs.')
        chosen_scores=scores[policy]
    return chosen_scores.argsort(descending=True,stable=True)[:budget]


def score_tiles(rgb, depth, confidence=None, *, pose=None, anchor=None):
    rgb=sampled(rgb)
    depth=sampled(depth)
    log_depth=depth.clamp_min(1e-6).log()
    rgb_detail=tile_mean(spatial_variation(rgb).mean(0))
    geom_detail=tile_mean(spatial_variation(log_depth))
    scores={'rgb_detail':rgb_detail,'depth_detail':geom_detail}
    if confidence is not None:
        scores['confidence']=-tile_mean(sampled(confidence))
    scores['joint_detail']=percentile_rank(rgb_detail)+percentile_rank(geom_detail)
    if anchor is not None and pose is not None:
        mismatch=anchor_mismatch(rgb,depth,pose,anchor)
        scores['memory_disagreement']=mismatch
        scores['memory_and_detail']=percentile_rank(mismatch)+percentile_rank(geom_detail)
        scores['memory_and_rgb']=percentile_rank(mismatch)+percentile_rank(rgb_detail)
    return scores


def select_tiles(rgb,depth,confidence=None,*,pose=None,anchor=None,budget=5,policy='memory_disagreement'):
    """Return native-grid tile IDs in priority order. Tiles are 48 high by 64 wide."""
    scores=score_tiles(rgb,depth,confidence,pose=pose,anchor=anchor)
    if policy not in scores:
        if anchor is None and policy.startswith('memory'):
            policy='joint_detail'
        else:
            raise ValueError(f'Available tile signals are {list(scores)}')
    return scores[policy].argsort(descending=True,stable=True)[:budget]


def audit(seq,split,low_branch,budgets=(1,5,12)):
    import sys
    from pathlib import Path
    import numpy as np
    from common_keyframe_alignment import OUT,keyframe_reference,require_paired
    from score_clip import registered_samples_for_image,sampled_pixels
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'baseline/lingbot-map-v2'))
    from lingbot_map2.utils.load_fn import load_images
    meta,manifest,raw,_,_,_,sim=keyframe_reference(split,seq)
    folder=OUT/split/low_branch/seq
    require_paired(folder,meta)
    lowposes=torch.from_numpy(np.load(folder/'poses.npy'))
    with np.load(folder/'depth_samples.npz') as low, np.load(OUT/split/'native'/seq/'depth_samples.npz') as full:
        ids=low['ids']
        np.testing.assert_equal(ids,full['ids'])
        d_low,d_high=low['depth'],full['depth']
        k,conf=low['intrinsics'],low['confidence']
    _,_,u,v=sampled_pixels()
    commit_ids=set(meta['commit_ids'])
    tags={}
    probe_scores=[]
    probe_indices=[]
    probe_frames=[]
    evaluated_frames=[]
    probe=None
    anchor=None
    loss=[]
    gain=[]
    valid_tiles=[]
    ages=[]
    for i,frame in enumerate(ids):
        rgb=load_images([manifest['images'][frame]])[0,0]
        z=torch.from_numpy(d_low[i]).float()
        pose=lowposes[frame-raw[0]]
        if frame in commit_ids:
            anchor=Anchor(z,sampled(rgb),torch.from_numpy(k[i]),pose)
            anchor_idx=frame
            continue
        if anchor is None:
            raise ValueError('First measured ordinary frame is missing an archived reference.')
        ages.append(int(frame-anchor_idx))
        evaluated_frames.append(int(frame))
        signals=score_tiles(rgb,z,torch.from_numpy(conf[i]),pose=pose,anchor=anchor)
        signals.update(pre_scores(rgb,anchor.depth,anchor.rgb))
        previous_commits=[f for f in meta['commit_ids'] if f<frame]
        if len(previous_commits)>=2:
            prior,last=previous_commits[-2:]
            pred_pose=predict_pose(lowposes[prior-raw[0]],lowposes[last-raw[0]],(frame-last)/(last-prior))
        else:
            pred_pose=anchor.pose
        signals.update(projected_scores(rgb,anchor,pred_pose))
        # A real full-model read could supply this observation causally without
        # advancing the state. Simulate one independent probe per 32 input frames.
        if (frame-raw[0]) % 32 == 5:
            native_depth=torch.from_numpy(d_high[i]).float()
            delta=(native_depth.clamp_min(1e-6).log()-z.clamp_min(1e-6).log())
            disagreement=(delta-delta.median()).abs()
            low_err,support_low=anchor_mismatch(sampled(rgb),z,pose,anchor,pixelwise=True)
            high_err,support_high=anchor_mismatch(sampled(rgb),native_depth,pose,anchor,pixelwise=True)
            verified=(low_err-high_err)*torch.minimum(support_low,support_high)
            probe=(sampled(rgb), disagreement, verified)
            probe_frames.append(int(frame))
        elif probe is not None:
            prev_rgb,magnitude,verified=probe
            displaced=_transport_detail(sampled(rgb),prev_rgb,[magnitude,verified])
            proxy={
                'probe_magnitude':tile_mean(magnitude),
                'probe_moved_magnitude':tile_mean(displaced[0]),
                'probe_verified_gain':tile_mean(verified),
                'probe_moved_verified_gain':tile_mean(displaced[1]),
                'probe_and_pre_detail':percentile_rank(tile_mean(displaced[0]))+percentile_rank(signals['pre_moved_detail']),
                'probe_and_anchor':percentile_rank(tile_mean(displaced[0]))+percentile_rank(signals['memory_disagreement']),
            }
            probe_scores.append({name:values.numpy() for name,values in proxy.items()})
            probe_indices.append(len(gain))
        for name,values in signals.items():
            tags.setdefault(name,[]).append(values.numpy())
        gt=registered_samples_for_image(manifest['images'][frame],u,v)
        good=np.isfinite(gt)&(gt>0)
        scores=[]
        for depth in (d_low[i],d_high[i]):
            error=np.zeros_like(gt,dtype='float64')
            error[good]=np.abs(depth[good].astype(float)*sim[0]-gt[good])/gt[good]
            scores.append(error.reshape(6,6,8,8).sum(axis=(1,3)).ravel())
        loss.append(scores[0])
        gain.append(scores[0]-scores[1])
        valid_tiles.append(good.reshape(6,6,8,8).sum(axis=(1,3)).ravel())
    gain,loss,valid_tiles=map(np.asarray,(gain,loss,valid_tiles))
    tags={k:np.stack(v) for k,v in tags.items()}
    lattice=np.indices((ROWS,COLS),dtype=float)
    center=-((lattice[0]-(ROWS-1)/2)**2+(lattice[1]-(COLS-1)/2)**2).ravel()
    tags['center_only']=np.broadcast_to(center,gain.shape)
    results={}
    block_index=(np.asarray(evaluated_frames)-raw[0])//16
    n_blocks=int(block_index.max()+1)
    bootstrap=np.random.default_rng(46381).integers(n_blocks,size=(2048,n_blocks))
    block_den=np.bincount(block_index,weights=valid_tiles.sum(axis=1),minlength=n_blocks)
    boot_den=block_den[bootstrap].sum(axis=1)
    def block_interval(savings):
        block_num=np.bincount(block_index,weights=savings,minlength=n_blocks)
        values=100*block_num[bootstrap].sum(axis=1)/boot_den
        return [float(x) for x in np.percentile(values,[2.5,97.5])]
    high_loss=loss.sum(axis=1)-gain.sum(axis=1)
    for budget in budgets:
        denominator=valid_tiles.sum()
        total=loss.sum()
        pct=lambda v:float(100*v/denominator)
        stats={'low':pct(total),'full':pct(high_loss.sum()),'random':pct(total-budget/48*gain.sum())}
        for name, array in dict(**tags,oracle=gain).items():
            order=np.argsort(-array,axis=1,kind='stable')[:,:budget]
            savings=np.take_along_axis(gain,order,axis=1).sum(axis=1)
            chosen=np.zeros_like(gain)
            np.put_along_axis(chosen,order,1.,axis=1)
            # Pick a different frame's mask, uniformly. This preserves the spatial
            # histogram and budget but breaks alignment to the current observation.
            shuffled=(chosen.sum(axis=0,keepdims=True)-chosen)/(len(gain)-1)
            shuffled_savings=(shuffled*gain).sum(axis=1)
            stats[name]=dict(absrel=pct(total-savings.sum()),recovery_vs_random_pp=pct(savings.sum()-budget/48*gain.sum()),
                             shuffled_absrel=pct(total-shuffled_savings.sum()),
                             improvement_vs_shuffled_pp=pct((savings-shuffled_savings).sum()),
                             vs_random_block_ci95_pp=block_interval(savings-budget/48*gain.sum(axis=1)),
                             vs_shuffled_block_ci95_pp=block_interval(savings-shuffled_savings),
                             improved=int((savings>0).sum()),worse=int((savings<0).sum()),
                             vs_random_better=int((savings>budget/48*gain.sum(axis=1)).sum()),
                             selected_valid_fraction=float(np.take_along_axis(valid_tiles,order,axis=1).sum()/denominator))
        results[budget]=stats
    probe_results={}
    if probe_indices:
        subset=np.asarray(probe_indices)
        sub_gains, sub_loss,sub_valid=gain[subset],loss[subset],valid_tiles[subset].sum()
        budget=5
        priors={name:np.stack([row[name] for row in probe_scores]) for name in probe_scores[0]}
        rankings={**{name:values[subset] for name,values in tags.items()},**priors,'oracle':sub_gains}
        errors={'low':float(100*sub_loss.sum()/sub_valid),
                'full':float(100*(sub_loss.sum()-sub_gains.sum())/sub_valid),
                'random':float(100*(sub_loss.sum()-budget/48*sub_gains.sum())/sub_valid)}
        for name,array in rankings.items():
            selection=np.argsort(-array,axis=1,kind='stable')[:,:budget]
            scores=np.take_along_axis(sub_gains,selection,axis=1).sum(1)
            errors[name]=float(100*(sub_loss.sum()-scores.sum())/sub_valid)
        probe_results=dict(probe_frames=probe_frames,selection_frames=len(subset),budget=budget,absrel_percent=errors,
                           schedule='Synthetic paired ordinary frame at offset 5 in each consecutive group of 32 raw inputs. Probe and cold-start frames are excluded. This isolates score quality without measuring probe cost.')
    return dict(sequence=seq,source=low_branch,frames=len(gain),causal_anchor_age_range=[min(ages),max(ages)],paired_probe=probe_results,
                evaluation='AbsRel percent on registered sensor depth. Counterfactual splice of paired low/native neural outputs on ordinary frames. Selectors never see GT or native ordinary-frame outputs except the eight explicitly simulated probes in paired_probe.',
                uncertainty='Paired bootstrap over consecutive blocks of 16 raw frames, 2048 draws, descriptive interval within the clip, not a cross-scene significance test.',
                region_grid=[6,8],region_size=[48,64],archived_depth_sampling_stride=8,
                valid_pixels=int(valid_tiles.sum()),budgets=results)


if __name__=='__main__':
    import argparse
    import json
    from common_keyframe_alignment import CLIPS,OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--scene',choices=['office','stairs','redkitchen','fire','pumpkin'],required=True)
    parser.add_argument('--low',default='grid.mixed_320')
    args=parser.parse_args()
    torch.set_num_threads(1)
    available=(*CLIPS, ('region_new','7scenes/fire'), ('region_new','7scenes/pumpkin'))
    split,seq=next((s,q) for s,q in available if q.endswith('/'+args.scene))
    result=audit(seq,split,args.low)
    target=OUT/f'region_policy_{args.scene}_{args.low}.json'
    target.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(target)
    print(json.dumps(result['budgets'][5],indent=2))
