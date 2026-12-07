"""Repair visible holes using an earlier committed RGB-D observation in the same scene coordinate system."""
from collections import deque
from types import MethodType

import cv2
import torch
from torch.nn import functional as F

from robust import RobustStream


def donor_splat(anchor, target_K, world_to_target, h, w):
    """Only the closest source point at a target pixel is a candidate. Unseen pixels stay empty."""
    T=world_to_target @ anchor['pose']
    xyz=T[:3,:3] @ anchor['point'] + T[:3,3:4]
    z=xyz[2].contiguous()
    u=(xyz[0]*target_K[0,0]/z.clamp_min(1e-7)+target_K[0,2]).round().long()
    v=(xyz[1]*target_K[1,1]/z.clamp_min(1e-7)+target_K[1,2]).round().long()
    valid=(z>0)&z.isfinite()&(u>=0)&(u<w)&(v>=0)&(v<h)
    count=h*w
    src=torch.arange(count,device=z.device)
    packed=(z.float().view(torch.int32).long()<<32) | src
    sentinel=torch.iinfo(torch.int64).max
    minimum=torch.full((count+1,),sentinel,dtype=torch.int64,device=z.device)
    minimum.scatter_reduce_(0,torch.where(valid,v*w+u,count),packed,reduce='amin',include_self=True)
    choice=minimum[:-1]
    visible=choice!=sentinel
    ids=torch.where(visible,choice & 0xffffffff,0)
    return (z[ids].reshape(h,w),anchor['conf'].reshape(-1)[ids].reshape(h,w),
            anchor['rgb'].reshape(3,-1)[:,ids].reshape(3,h,w),visible.reshape(h,w))


def anchor_color_error(anchor, pose, depth, rgb, rays):
    h,w=depth.shape
    x,y=rays
    K=anchor['K']
    z=depth.flatten()
    xyz=torch.stack(((x-K[0,2])*z/K[0,0],(y-K[1,2])*z/K[1,1],z))
    T=anchor['inverse'] @ pose
    point=T[:3,:3] @ xyz+T[:3,3:4]
    u=point[0]*K[0,0]/point[2].clamp_min(1e-7)+K[0,2]
    v=point[1]*K[1,1]/point[2].clamp_min(1e-7)+K[1,2]
    grid=torch.stack((2*u/(w-1)-1,2*v/(h-1)-1),dim=-1).reshape(1,h,w,2)
    sample=F.grid_sample(anchor['rgb'][None],grid,align_corners=True)[0]
    residual=(sample-rgb).abs().mean(0)
    return torch.where((grid[0].abs()<=1).all(-1)&(point[2].reshape(h,w)>0),residual,1.)


def fuse(depth, conf, old_depth, old_conf, old_rgb, visible, rgb, active_error):
    holes=conf<=0
    donor_error=(old_rgb-rgb).abs().mean(dim=0)
    agreement=visible & (old_conf>0) & (donor_error<.075)
    # Reject isolated color matches. Black inactive pixels are masked before the spatial vote.
    coherent=F.avg_pool2d(agreement[None,None].float(),3,stride=1,padding=1)[0,0]>=.33
    # A farther donor stays occluded behind an already observed nearer surface.
    contradiction=(active_error>.16)&(donor_error+.075<active_error)&(old_depth<=1.03*depth)
    accepted=agreement & coherent & (holes|contradiction)
    return torch.where(accepted,old_depth,depth),torch.where(accepted,old_conf,conf),accepted


class MultiWarp(RobustStream):
    def __init__(self,model,**kw):
        super().__init__(model,refresh_on_failure=True,**kw)
        self.committed_anchors=deque(maxlen=2)
        self.on_commit=False
        self.tracking_stats.update(second_anchor_reads=0,depth_repairs=0,hole_repairs=0,conflict_repairs=0)

    def anchor_update(self,img,pred):
        super().anchor_update(img,pred)
        a=self.anchor
        a['rgb']=img.reshape(-1,3,*img.shape[-2:])[-1].to(self.output_device).clone()
        a['pose']=torch.as_tensor(a['c2w'],device=self.output_device)
        a['inverse']=torch.linalg.inv_ex(a['pose'],check_errors=False)[0]
        if self.on_commit:
            self.committed_anchors.append(a)

    @torch.inference_mode()
    def online(self,frame,*,persistent=True):
        self.on_commit=persistent
        s=self.tracking_stats
        before=s['tracked']
        pred=super().online(frame,persistent=persistent)
        if pred is None:return pred
        dev=self.output_device
        conf=torch.as_tensor(pred['depth_conf'],device=dev)
        none=torch.zeros_like(conf,dtype=torch.bool)
        pred['warp_holes']=pred['repair_mask']=none
        if persistent or s['tracked']==before:return pred
        holes=conf<=0
        pred['warp_holes']=holes
        donor=next((a for a in reversed(self.committed_anchors) if a is not self.anchor),None)
        if donor is None:return pred
        rgb=self.model.prepare(frame)[0,0].to(dev)
        h,w=rgb.shape[-2:]
        depth=torch.as_tensor(pred['depth'],device=dev).reshape(h,w)
        pose=torch.as_tensor(pred['poses_c2w'],device=dev).reshape(4,4)
        # All candidate points are in native per-stream scale; no per-frame depth adjustment.
        inverse=torch.linalg.inv_ex(pose,check_errors=False)[0]
        z,c,color,visible=donor_splat(donor,self.anchor['K'],inverse,h,w)
        error=anchor_color_error(self.anchor,pose,depth,rgb,self.rays)
        new,confidence,valid=fuse(depth,conf.reshape(h,w),z,c,color,visible,rgb,error)
        n,nh=torch.stack((valid.sum(),(valid & holes.reshape(h,w)).sum())).tolist()
        s['second_anchor_reads']+=1;s['depth_repairs']+=n
        s['hole_repairs']+=nh;s['conflict_repairs']+=n-nh
        pred['repair_mask']=valid.reshape_as(none)
        for key,out in [('depth',new),('depth_conf',confidence)]:
            out=out.reshape(pred[key].shape)
            pred[key]=out.numpy() if dev.type=='cpu' else out
        return pred


def install(model,variant):
    if variant!='visible':raise ValueError(variant)
    cv2.setNumThreads(2)
    def create(owner,**kw):
        if owner._stream is not None:raise RuntimeError('active stream')
        owner._stream=MultiWarp(owner,**kw)
        return owner._stream
    model.create_stream=MethodType(create,model)
    return model
