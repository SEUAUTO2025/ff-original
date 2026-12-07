"""Frozen 13-feature depth correction shared by calibration and streaming inference."""
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from region_policy import locations, sampled

MODEL = Path(__file__).resolve().parents[2]/'outputs/lingbot2_neural_regions/depth_residual_ridge_model.json'


def mean(z,window):
    a=z.reshape(-1,1,36,64)
    return F.avg_pool2d(a,window,1,window//2,count_include_pad=False).reshape_as(z)


def pixel_features(rgb,depth,confidence,k,pose,anchor):
    z=sampled(depth);logz=z.clamp_min(1.e-6).log()
    rgb=rgb.reshape(3,288,512).float()
    high=sampled(rgb)
    avg=F.avg_pool2d(rgb[None],8,8)[0]
    conf=sampled(confidence).clamp_min(1.e-6).log()
    relconf=(conf-conf.median()).clamp(-2,2)
    z3,z7=mean(logz,3),mean(logz,7)
    gray=avg.mean(0);ig=mean(gray,5)
    slope=(mean(gray*logz,5)-ig*mean(logz,5))/(mean(gray.square(),5)-ig.square()+.003)
    guided=mean(logz,5)+slope.clamp(-2,2)*(high.mean(0)-ig)-logz
    native_alias=slope.clamp(-2,2)*(high.mean(0)-gray)
    nz=F.unfold(F.pad(logz[None,None],(1,1,1,1),mode='replicate'),3).reshape(9,36,64)
    ng=F.unfold(F.pad(avg[None],(1,1,1,1),mode='replicate'),3).reshape(3,9,36,64)
    w=torch.exp(-((ng-high[:,None])**2).mean(0)/.02)
    bilateral=(w*(nz-logz[None])).sum(0)/w.sum(0).clamp_min(.01)
    x,y=locations(z.device)
    rays=torch.stack(((x-k[0,2])/k[0,0],(y-k[1,2])/k[1,1],torch.ones_like(x)))
    rot=anchor.pose[:3,:3].T@pose[:3,:3]
    t=anchor.pose[:3,:3].T@(pose[:3,3]-anchor.pose[:3,3])
    ray=(rot@rays.flatten(1)).reshape_as(rays)
    src=ray*z+t[:,None,None]
    rz=src[2].clamp_min(1e-6)
    u=(src[0]/rz*anchor.K[0,0]+anchor.K[0,2]-4)/8
    v=(src[1]/rz*anchor.K[1,1]+anchor.K[1,2]-4)/8
    grid=torch.stack((u/63*2-1,v/35*2-1),dim=-1)[None]
    stored=F.grid_sample(torch.cat((sampled(anchor.depth)[None],sampled(anchor.rgb)))[None],grid,
                         align_corners=True,padding_mode='border')[0]
    old_est=(stored[0]-t[2])/ray[2].clamp_min(.2)
    delta=old_est.clamp_min(1e-6).log()-logz
    visible=(u>=0)&(u<=63)&(v>=0)&(v<=35)&(src[2]>0)&(ray[2]>.2)&(old_est>0)
    support=visible*torch.exp(-3*(stored[1:]-high).abs().mean(0))
    anchored=delta.clamp(-.25,.25)*support
    detrended=anchored-support*mean(anchored,5)/mean(support,5).clamp_min(.12)
    features=(logz-logz.median(),relconf,z3-logz,z7-logz,guided,native_alias,bilateral,anchored,
              detrended,anchored*(-relconf).clamp(0,2),(mean(logz.square(),5)-mean(logz,5).square()).clamp_min(0).sqrt(),
              1-support,high.mean(0)-gray)
    return torch.stack(features,dim=-1)


def load_coefficients(device):
    data=json.loads(MODEL.read_text())
    return (torch.tensor(data['weights_raw'],device=device,dtype=torch.float32),data['bias_raw'])


def readout(rgb,depth,confidence,k,pose,anchor,weights,bias):
    return (pixel_features(rgb,depth,confidence,k,pose,anchor)@weights+bias).clamp(-.12,.12)


def apply_native(rgb,depth,confidence,k,pose,anchor,selected_ids,parameters):
    """Preserves original depth outside the chosen tiles. All tensors can stay GPU-resident."""
    correction=readout(rgb,depth,confidence,k,pose,anchor,*parameters)
    interp=F.interpolate(correction[None,None],size=(281,505),mode='bilinear',align_corners=True)
    interp=F.pad(interp,(4,3,4,3),mode='replicate')[0,0]
    mask=torch.zeros(48,dtype=torch.bool,device=depth.device)
    mask[selected_ids]=True
    selected=mask.reshape(6,8).repeat_interleave(48,0).repeat_interleave(64,1)
    out=torch.where(selected,depth.reshape(288,512)*interp.exp(),depth.reshape(288,512))
    return out.reshape_as(depth)


