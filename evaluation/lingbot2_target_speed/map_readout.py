"""Apply a scene-disjoint calibrated tile selector and frozen local neural readout on the GPU."""
import json
import math
from pathlib import Path
from types import MethodType

import torch

import fast_region
from grid import SIZES
from post_neural import HEIGHT, WIDTH, refine
from region_policy import Anchor, anchor_mismatch, sampled, spatial_variation, tile_mean


MODEL = Path(__file__).resolve().parents[2]/'outputs/lingbot2_neural_regions/map_gain_ridge_model.json'


def spatial_grid(device):
    y,x=torch.meshgrid(torch.arange(6,device=device),torch.arange(8,device=device),indexing='ij')
    x,y=2*(x.flatten()+.5)/8-1,2*(y.flatten()+.5)/6-1
    return torch.cat((torch.stack((x,y,x*x,y*y,x*y),dim=1),torch.eye(48,device=device)),dim=1)


def frame_features(rgb,z,confidence,pose,anchor,xy):
    logz=z.clamp_min(1.e-6).log()
    logc=confidence.clamp_min(1.e-6).log()
    mean=tile_mean(logz)
    variance=(tile_mean(logz.square())-mean.square()).clamp_min(0)
    delta,support=anchor_mismatch(rgb,z,pose,anchor,pixelwise=True)
    values=torch.stack([*[tile_mean(c) for c in rgb],tile_mean(spatial_variation(rgb).mean(0)),
                        mean-logz.median(),variance.sqrt(),tile_mean(spatial_variation(logz)),
                        tile_mean(logc)-logc.median(),tile_mean(support*delta),tile_mean(support),
                        tile_mean((support>0).float())],dim=1)
    pair=values[:,None,:]-values[None,:,:]
    ranks=((pair>0).sum(1)+.5*((pair==0).sum(1)-1))/47
    return torch.cat((xy,values,ranks),dim=1)


def install(model,label):
    which,budget=label.split('_')
    compiled=which in ('compiledsensor','allcompiled')
    everywhere=which in ('allcompiled','allconstant')
    if compiled:which='sensor'
    if which=='allconstant':which='scalar'
    target={'map':'full_map','depth':'full_depth','position':'xy_map',
            'sensor':'full_map','scalar':'full_map','sensorposition':'xy_map'}[which]
    budget=int(budget)
    if (everywhere and budget!=48) or (not everywhere and budget not in (2,5)):raise ValueError(label)
    config=json.loads(MODEL.read_text())
    if config['train_rooms']!=['office','stairs','redkitchen']:raise ValueError('Unexpected calibration rooms')
    device=model.device
    if which.startswith('sensor') or which=='scalar':
        from depth_readout import MODEL as CORRECTION_MODEL, apply_native, load_coefficients
        correction=load_coefficients(device)
        scale=math.exp(json.loads(CORRECTION_MODEL.read_text())['constant'])
    weights=torch.tensor(config['models'][target]['coefficients'],device=device,dtype=torch.float64)
    mean=torch.tensor(config['standardization_mean'][:len(weights)],device=device,dtype=torch.float64)
    std=torch.tensor(config['standardization_std'][:len(weights)],device=device,dtype=torch.float64)
    xy=spatial_grid(device)
    all_tiles=torch.arange(48,device=device)
    if compiled:
        def choose_and_correct(rgb,z,conf,k,pose,reference_depth,reference_rgb,reference_k,reference_pose):
            ref=Anchor(reference_depth,reference_rgb,reference_k,reference_pose)
            if everywhere:
                chosen=all_tiles
            else:
                feat=frame_features(sampled(rgb),sampled(z),conf,pose,ref,xy)
                scores=((feat.double()-mean)/std) @ weights
                chosen=scores.argsort(descending=True,stable=True)[:budget]
            out=apply_native(rgb,z,conf,k,pose,ref,chosen,correction)
            return out,chosen
        fused=torch.compile(choose_and_correct,fullgraph=True,dynamic=False)
    fast_region.install(model,'uniform_384')
    original=model.create_stream

    def create(owner,**kwargs):
        stream=original(**kwargs)
        forward=stream.online
        step=0
        anchor=None
        stream.coarse_depth_read=None
        stream.selected=torch.empty(0,dtype=torch.long,device=device)

        def online(frame,*,persistent=True):
            nonlocal step,anchor
            pred=forward(frame,persistent=persistent)
            index=step
            step+=1
            if pred is None:return None
            rgb=owner.prepare(frame)[0,-1].to(device)
            z=pred['depth'][-1].reshape(HEIGHT,WIDTH)
            pose=pred['poses_c2w'][-1]
            stream.coarse_depth_read=z
            if persistent:
                if anchor is None or index%4 == (index//4)%4:
                    anchor=Anchor(sampled(z).clone(),sampled(rgb).clone(),pred['intrinsics'][-1].clone(),pose.clone())
                stream.selected=stream.selected[:0]
                return pred
            conf=sampled(pred['depth_conf'][-1].reshape(HEIGHT,WIDTH))
            if everywhere and which=='scalar':
                stream.selected=all_tiles
                pred['depth']=(z*scale).reshape_as(pred['depth'])
                return pred
            if compiled:
                out,selected=fused(rgb,z,conf,pred['intrinsics'][-1],pose,anchor.depth,anchor.rgb,anchor.K,anchor.pose)
                stream.selected=selected
                pred['depth']=out.reshape_as(pred['depth'])
                return pred
            feat=frame_features(sampled(rgb),sampled(z),conf,pose,anchor,xy) if target!='xy_map' else xy
            scores=((feat.double()-mean)/std) @ weights
            selected=scores.argsort(descending=True,stable=True)[:budget]
            stream.selected=selected
            if which.startswith('sensor'):
                out=apply_native(rgb,z,conf,pred['intrinsics'][-1],pose,anchor,selected,correction)
            elif which=='scalar':
                mask=torch.zeros(48,dtype=torch.bool,device=device)
                mask[selected]=True
                field=mask.reshape(6,8).repeat_interleave(48,0).repeat_interleave(64,1)
                out=torch.where(field,z*scale,z)
            else:
                out=refine(owner._native.aggregator,rgb,z,selected,SIZES[384])
            pred['depth']=out.reshape_as(pred['depth'])
            return pred
        stream.online=online
        return stream

    model.create_stream=MethodType(create,model)
    return model
