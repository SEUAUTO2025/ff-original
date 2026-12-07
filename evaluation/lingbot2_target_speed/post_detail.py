"""Refine a small number of current neural depth tiles against high-resolution RGB-D memory."""
from functools import lru_cache
from types import MethodType

import numpy as np
import torch
from torch.nn import functional as F

from region_policy import Anchor, anchor_mismatch, sampled, spatial_variation, tile_mean


H, W, HEIGHT, WIDTH = 288, 512, 48, 64
HALO = 8
BUDGET = 5


@lru_cache(maxsize=8)
def offsets(device):
    return torch.meshgrid(torch.arange(-HALO,HEIGHT+HALO,device=device),
                          torch.arange(-HALO,WIDTH+HALO,device=device),indexing='ij')


def box_mean(array, width):
    return F.avg_pool2d(array,width,stride=1,padding=width//2,count_include_pad=False)


def guide_log_depth(z, colors):
    # Locally linear guided filter with original RGB luminance. A 9x9 window
    # followed by coefficient averaging needs the full 8-pixel halo.
    light=colors.mean(dim=1,keepdim=True)
    z_mean=box_mean(z,9)
    i_mean=box_mean(light,9)
    var=box_mean(light.square(),9)-i_mean.square()
    cov=box_mean(light*z,9)-i_mean*z_mean
    slope=cov/(var.clamp_min(0)+.0016)
    return box_mean(slope,9)*light+box_mean(z_mean-slope*i_mean,9)


def memory_residual(y,x,log_z,colors,target_k,pose,anchor):
    """Infer a bounded correction to the present geometry along the current camera ray."""
    src=anchor.pose.reshape(4,4)
    r=src[:3,:3].T@pose[:3,:3]
    t=src[:3,:3].T@(pose[:3,3]-src[:3,3])
    xy=torch.stack(((x-target_k[0,2])/target_k[0,0],(y-target_k[1,2])/target_k[1,1],
                    torch.ones_like(x)),dim=1)
    ray=torch.einsum('ij,bjhw->bihw',r,xy)
    xyz=ray*log_z.exp()+t[None,:,None,None]
    src_k=anchor.K
    u=xyz[:,0]*src_k[0,0]/xyz[:,2].clamp_min(1e-6)+src_k[0,2]
    v=xyz[:,1]*src_k[1,1]/xyz[:,2].clamp_min(1e-6)+src_k[1,2]
    grid=torch.stack((u/(W-1)*2-1,v/(H-1)*2-1),dim=-1)
    bank=anchor.bank
    observations=F.grid_sample(bank.expand(len(grid),-1,-1,-1),grid,mode='bilinear',
                               align_corners=True,padding_mode='border')
    target_z=(observations[:,:1]-t[2])/ray[:,2:3].clamp_min(.2)
    delta=target_z.clamp_min(1e-6).log()-log_z
    rgb_error=(observations[:,1:]-colors).abs().mean(1,keepdim=True)
    valid=((grid.abs()<=1).all(-1)[:,None] & (xyz[:,2:3]>0) & (ray[:,2:3]>.2)
           & (target_z>0) & (delta.abs()<.25))
    trust=valid.to(delta.dtype)*torch.exp(-8*rgb_error)
    # Discount a local offset shared by all pixels: the current neural prediction
    # determines most of the low-frequency scale, old geometry refines boundaries.
    mean=box_mean(delta.clamp(-.25,.25)*trust,15)/box_mean(trust,15).clamp_min(.10)
    return (.7*trust*(delta.clamp(-.25,.25)-.70*mean)).clamp(-.12,.12)


def refine(rgb,depth,tiles,target_k,pose,anchor,mode,coeff=None,teacher=None):
    dy,dx=offsets(depth.device)
    yy=(tiles[:,None,None]//8*HEIGHT+dy).clamp(0,H-1)
    xx=(tiles[:,None,None]%8*WIDTH+dx).clamp(0,W-1)
    colors=rgb[:,yy,xx].permute(1,0,2,3).contiguous().float()
    z=depth[yy,xx].float().clamp_min(1e-6).log()[:,None]
    guided=guide_log_depth(z,colors)-z
    if mode=='guided':
        refined=z+guided
    else:
        residual=memory_residual(yy.float(),xx.float(),z,colors,target_k,pose,anchor)
        guided=guided.clamp(-.05,.05)
        if teacher is not None:
            expected=teacher[yy,xx].float().clamp_min(1e-6).log()[:,None]-z
            target=expected-.70*box_mean(expected,15)
            center=(slice(None),0,slice(HALO,-HALO),slice(HALO,-HALO))
            features=torch.stack((residual[center],guided[center]),dim=-1).reshape(-1,2)
            output=target[center].reshape(-1).clamp(-.12,.12)
            # A tiny diagonal damping prior keeps nearly flat tiles well-conditioned.
            cov=features.T@features/len(features)
            rhs=features.T@output/len(features)
            reg=2e-5
            a,b,c=cov[0,0]+reg,cov[0,1],cov[1,1]+reg
            determinant=(a*c-b.square()).clamp_min(1e-12)
            return (torch.stack((c*rhs[0]-b*rhs[1],a*rhs[1]-b*rhs[0]))/determinant).clamp(0,2)
        refined=z+(residual+.30*guided if coeff is None else coeff[0]*residual+coeff[1]*guided)
    middle=(slice(None),slice(HALO,-HALO),slice(HALO,-HALO))
    output=depth.clone()
    output[yy[middle],xx[middle]]=refined[:,0][middle].exp().to(depth.dtype)
    return output


class RegionRefiner:
    def __init__(self,stream,model,route):
        self.stream=stream
        self.run=stream.online
        self.model=model
        self.route=route
        self.anchor=None
        self.reads=0
        self.coeff=None
        self.probe_count=0
        if route=='calfit':
            adapter=self.run.__self__
            if not hasattr(adapter,'observe'):
                raise ValueError('calfit requires a paired-probe base (cal320).')
            old_observe=adapter.observe
            def observe(low,high):
                old_observe(low,high)
                if self.anchor is None:
                    return
                approximate=F.interpolate(low['z'],size=(H,W),mode='bilinear',align_corners=False).reshape(H,W)
                teacher=torch.as_tensor(high['depth'][-1],device=approximate.device).reshape(H,W)
                tiles=self.choose(self.current_rgb,approximate,low['cam'])
                measured=refine(self.current_rgb,approximate,tiles,low['k'],low['cam'],self.anchor,
                                'memory',teacher=teacher)
                self.coeff=measured if self.coeff is None else .5*(self.coeff+measured)
                self.probe_count+=1
                self.stats['post_fit_probes']=self.probe_count
            adapter.observe=observe
        stream.selected=torch.empty(0,dtype=torch.long,device=model.device)
        self.stats=getattr(stream,'tracking_stats',{})
        self.stats.update(post_reads=0,post_pixels_per_read=BUDGET*HEIGHT*WIDTH)
        stream.tracking_stats=self.stats

    def choose(self,rgb,depth,pose):
        device=depth.device
        if self.route=='fixed':
            return torch.as_tensor([3,14,24,33,44],device=device)
        if self.route=='random':
            # Deterministic non-adaptive sequence, fully reproducible and GPU-local.
            all_ids=torch.arange(48,device=device)
            center_ids=(self.reads+1)*8191+all_ids*131
            hashed=(center_ids^(center_ids>>3))*2654435761
            hashed=(hashed^(hashed>>16))*2246822519
            return (hashed^(hashed>>13)).argsort()[:BUDGET]
        if self.route=='texture':
            scores=tile_mean(spatial_variation(sampled(rgb)).mean(0))
        else:
            scores=anchor_mismatch(sampled(rgb),sampled(depth),pose,self.anchor)
        ids=scores.argsort(descending=True,stable=True)[:BUDGET]
        if self.route=='shift':
            ids=((ids//8+3)%6)*8+(ids%8+4)%8
        return ids

    @torch.inference_mode()
    def online(self,frame,*,persistent=True):
        device=self.model.device
        rgb=self.model.prepare(frame)[0,-1].to(device).float()
        if self.route=='calfit':
            self.current_rgb=rgb
        pred=self.run(frame,persistent=persistent)
        if pred is None:
            return pred
        d=torch.as_tensor(pred['depth'][-1],device=device).reshape(H,W)
        pose=torch.as_tensor(pred['poses_c2w'][-1],device=device).reshape(4,4).float()
        k=torch.as_tensor(pred['intrinsics'][-1],device=device).reshape(3,3).float()
        if persistent:
            self.anchor=Anchor(d.clone(),rgb.clone(),k.clone(),pose.clone())
            self.anchor.bank=torch.cat((self.anchor.depth[None],self.anchor.rgb),dim=0)[None]
            self.stream.selected=torch.empty(0,dtype=torch.long,device=device)
        elif self.anchor is not None:
            ids=self.choose(rgb,d,pose)
            self.stream.selected=ids
            adjusted=refine(rgb,d,ids,k,pose,self.anchor,'guided' if self.route=='guided' else 'memory',self.coeff)
            full=adjusted.reshape(pred['depth'].shape)
            pred['depth']=full.cpu().numpy() if isinstance(pred['depth'],np.ndarray) else full
            self.stats['post_reads']+=1
            self.reads+=1
        return pred


def install(model,variant):
    route,base=variant.split('_')
    if route not in ('memory','fixed','shift','texture','random','guided','calfit'):
        raise ValueError(variant)
    if base=='cal320':
        import paired_probe
        paired_probe.install(model,'grid320_field_4')
    elif base in ('320','384'):
        import grid
        grid.install(model,'mixed_320' if base=='320' else 'uniform_384')
    else:
        raise ValueError(variant)
    old=model.create_stream
    def create(owner,**kwargs):
        stream=old(**kwargs)
        wrapper=RegionRefiner(stream,owner,route)
        stream.online=wrapper.online
        return stream
    model.create_stream=MethodType(create,model)
    return model


def audit(policy, split, scene, base=None):
    """Compare modified and untouched pixels at the paired base's keyframe scale."""
    import json
    from common_keyframe_alignment import OUT,keyframe_reference,require_paired
    from score import sim3
    from score_clip import registered_samples_for_image,sampled_pixels
    seq='7scenes/'+scene
    base_suffix=policy.rsplit('_',1)[-1]
    if base is None:
        base={'320':'grid.mixed_320','384':'grid.uniform_384','cal320':'paired_probe.grid320_field_4'}[base_suffix]
    meta,manifest,raw,gt,native_poses,selected,_=keyframe_reference(split,seq)
    ref=OUT/split/base/seq
    candidate=OUT/split/policy/seq
    require_paired(ref,meta)
    require_paired(candidate,meta)
    base_poses=np.load(ref/'poses.npy')
    poses=np.load(candidate/'poses.npy')
    scale=sim3(base_poses[selected,:3,3],gt[selected,:3,3])[0]
    native_to_base=sim3(native_poses[selected,:3,3],base_poses[selected,:3,3])[0]
    with np.load(OUT/split/'native'/seq/'depth_samples.npz') as native:
        native_depth=native['depth']*native_to_base
        native_ids=native['ids']
    _,_,u,v=sampled_pixels()
    with np.load(ref/'depth_samples.npz') as a,np.load(candidate/'depth_samples.npz') as b:
        np.testing.assert_equal(a['ids'],b['ids'])
        np.testing.assert_equal(a['ids'],native_ids)
        depths_a,depths_b=a['depth'],b['depth']
        ids=a['ids']
        ordinary=~np.isin(ids,meta['commit_ids'])
        if 'routed_tiles' in b.files:
            tiles=b['routed_tiles'].reshape(-1,6,8)
        elif policy=='neural_tiles.fixed_256':
            # Earliest fixed run predated mask export. The implementation declares these fixed tile IDs.
            mask=np.zeros((len(ids),48),dtype=bool)
            mask[np.ix_(ordinary,np.array([3,14,24,33,44]))]=True
            tiles=mask.reshape(-1,6,8)
        else:
            raise ValueError(f'Missing per-read route masks for {policy}')
    assert np.all(np.sum(tiles[ordinary],axis=(1,2))==BUDGET)
    assert not tiles[~ordinary].any()
    mask=np.repeat(np.repeat(tiles,6,axis=1),8,axis=2)
    truth=np.stack([registered_samples_for_image(manifest['images'][f],u,v) for f in ids])
    valid=np.isfinite(truth)&(truth>0)
    diagnostics={}
    for name,region in [('selected',mask),('outside',~mask),('ordinary_outside',(~mask)&ordinary[:,None,None]),('all',np.ones_like(mask)),('ordinary',np.broadcast_to(ordinary[:,None,None],mask.shape))]:
        domain=region&valid
        errors=[]
        for depth in (depths_a,depths_b,native_depth):
            e=np.zeros_like(truth,dtype=np.float64)
            e[domain]=abs(depth[domain]*scale-truth[domain])/truth[domain]
            errors.append(e)
        wins=(errors[1]-errors[0]).sum((1,2))
        diagnostics[name]=dict(gt_samples=int(domain.sum()),base_absrel=float(100*errors[0].sum()/domain.sum()),
                               candidate_absrel=float(100*errors[1].sum()/domain.sum()),
                               native_absrel_in_base_gauge=float(100*errors[2].sum()/domain.sum()),
                               frames_improved=int((wins<0).sum()),frames_worse=int((wins>0).sum()))
    return dict(policy=policy,base=base,scene=scene,scale=float(scale),native_to_base_scale=float(native_to_base),raw_frames=len(raw),
                max_abs_pose_change=float(np.abs(poses-base_poses).max()),
                outside_raw_depth_equal=bool(np.array_equal(depths_a[~mask],depths_b[~mask])),
                metrics=diagnostics)


if __name__=='__main__':
    import argparse,json
    from common_keyframe_alignment import OUT,CLIPS
    args=argparse.ArgumentParser()
    args.add_argument('policy')
    args.add_argument('--base',default=None)
    args=args.parse_args()
    available=[]
    candidates=(*CLIPS,('region_new','7scenes/fire'),('region_new','7scenes/pumpkin'))
    for split,seq in candidates:
        if (OUT/split/args.policy/seq/'meta.json').is_file():
            available.append(audit(args.policy,split,seq.split('/')[1],base=args.base))
    path=OUT.parent/'lingbot2_neural_regions'/f'{args.policy}.local_depth.json'
    if available:
        path.write_text(json.dumps(available,indent=2)+'\n')
    print(json.dumps(available,indent=2))
