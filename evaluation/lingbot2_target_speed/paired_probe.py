"""Measure the frozen model's fine/coarse disagreement at a shared image and memory state."""
from types import MethodType
import numpy as np
import torch
from torch.nn import functional as F

from lingbot_map2.utils.rotation import quat_to_mat


def quat_product(a,b):
    v = a[:3]*b[3] + b[:3]*a[3] + torch.linalg.cross(a[:3],b[:3])
    return F.normalize(torch.cat((v,(a[3]*b[3]-torch.dot(a[:3],b[:3])).view(1))),dim=0)


def invert_pose(p):
    rotation = p[:3,:3].T
    return rotation, -(rotation @ p[:3,3])


def small_grid(d):
    return F.interpolate(d.reshape(1,1,288,512).float(),size=(72,128),mode='area')


def snapshot(pred):
    return dict(z=small_grid(torch.as_tensor(pred['depth'][-1])).clone(),
                cam=torch.as_tensor(pred['poses_c2w'][-1]).float().clone(),
                k=torch.as_tensor(pred['intrinsics'][-1]).float().clone(),
                q=F.normalize(torch.as_tensor(pred['pose_enc'][-1,3:7]).float(),dim=0).clone())


class PairedProbe:
    def __init__(self,stream,mode,period):
        self.stream=stream
        self.forward=stream.online
        self.mode=mode
        self.period=period
        self.reference=None
        self.stats=getattr(stream,'tracking_stats',{})
        self.stats.update(paired_probes=0, calibrated_transients=0)
        stream.tracking_stats=self.stats

    def observe(self,low,high):
        fine=snapshot(high)
        ratio=(fine['z'].clamp_min(1e-6).log()-low['z'].clamp_min(1e-6).log()).clamp(-.7,.7)
        # Preserve signed smooth scale errors and avoid copying depth edges at the wrong ray.
        low['bias']=F.avg_pool2d(F.pad(ratio,(1,1,1,1),mode='replicate'),3,stride=1)
        low['global_bias']=ratio.median()
        r,t=invert_pose(low['cam'])
        low['translation']=r @ fine['cam'][:3,3] + t
        inverse_q=torch.cat((-low['q'][:3],low['q'][3:]))
        low['delta_q']=quat_product(inverse_q,fine['q'])
        low['focal']=fine['k'].diagonal()[:2]/low['k'].diagonal()[:2]
        y,x=torch.meshgrid(torch.arange(72,device=r.device),torch.arange(128,device=r.device),indexing='ij')
        low['pixels']=torch.stack((4*x+1.5,4*y+1.5),dim=0).reshape(2,-1)
        # Ranking uses the last *observed* resolution discrepancy, with common scale removed.
        self.stream.region_prior=F.avg_pool2d((ratio-low['global_bias']).abs(),(12,16))[0,0]
        self.reference=low

    def transported_bias(self,pred,cam,k):
        ref=self.reference
        z=small_grid(torch.as_tensor(pred['depth'][-1]))
        xy=(ref['pixels']-k[:2,2:3])/k.diagonal()[:2,None]
        pts=torch.cat((xy,torch.ones_like(xy[:1])),dim=0)*z.flatten()
        r,t=invert_pose(ref['cam'])
        pts=(r @ cam[:3,:3]) @ pts + (r @ cam[:3,3]+t)[:,None]
        zp=pts[2].reshape_as(z)
        uv=pts[:2]/pts[2:3].clamp_min(1e-6)*ref['k'].diagonal()[:2,None]+ref['k'][:2,2:3]
        uv=(uv-1.5)/4
        grid=torch.stack((2*uv[0]/127-1,2*uv[1]/71-1),dim=-1).reshape(1,72,128,2)
        vals=F.grid_sample(torch.cat((ref['z'],ref['bias']),dim=1),grid,
                           mode='bilinear',padding_mode='border',align_corners=True)
        observed,delta=vals.split(1,dim=1)
        consistent=(grid.abs().amax(-1)[:,None]<=1)&(zp>0)&(torch.abs(observed-zp)<.12*zp)
        bias=torch.where(consistent,delta,ref['global_bias'])
        return F.interpolate(bias,size=(288,512),mode='bilinear',align_corners=False)

    def correct(self,pred):
        ref=self.reference
        cam=torch.as_tensor(pred['poses_c2w']).reshape(4,4).float()
        k=torch.as_tensor(pred['intrinsics']).reshape(3,3).float()
        enc=torch.as_tensor(pred['pose_enc']).reshape(-1).float().clone()
        pose=cam.clone()
        enc[3:7]=quat_product(F.normalize(enc[3:7],dim=0),ref['delta_q'])
        pose[:3,:3]=quat_to_mat(enc[3:7])
        pose[:3,3]=cam[:3,3]+cam[:3,:3] @ ref['translation']
        enc[:3]=pose[:3,3]
        intr=k.clone()
        intr[0,0]=k[0,0]*ref['focal'][0]
        intr[1,1]=k[1,1]*ref['focal'][1]
        enc[7]=2*torch.atan(144/intr[1,1])
        enc[8]=2*torch.atan(256/intr[0,0])
        corrected=dict(poses_c2w=pose[None],pose_enc=enc[None],intrinsics=intr[None])
        if self.mode in ('field','scalar'):
            bias=self.transported_bias(pred,cam,k) if self.mode=='field' else ref['global_bias']
            d=torch.as_tensor(pred['depth'])
            corrected['depth']=(d.reshape(288,512)*bias.exp().reshape(-1,1 if self.mode=='scalar' else 512)).reshape_as(d)
        for key,value in corrected.items():
            pred[key] = value.cpu().numpy() if isinstance(pred[key],np.ndarray) else value
        self.stats['calibrated_transients']+=1
        return pred

    @torch.inference_mode()
    def online(self,frame,*,persistent=True):
        count=self.stream._count
        probe=persistent and self.stream.ready and ((count-8)%self.period==0)
        low=snapshot(self.forward(frame,persistent=False)) if probe else None
        pred=self.forward(frame,persistent=persistent)
        if probe:
            self.observe(low,pred)
            self.stats['paired_probes']+=1
        if persistent or pred is None or self.reference is None or self.mode=='prior':
            return pred
        return self.correct(pred)


def install(model,variant):
    base,mode,period=variant.rsplit('_',2)
    if mode not in ('field','scalar','pose','prior'):
        raise ValueError(variant)
    if base.startswith('grid'):
        import grid
        grid.install(model,'mixed_'+base.removeprefix('grid'))
    else:
        import neural_tiles
        neural_tiles.install(model,base)
    create_original=model.create_stream
    def create(owner,**kw):
        stream=create_original(**kw)
        adapter=PairedProbe(stream,mode,int(period))
        stream.online=adapter.online
        return stream
    model.create_stream=MethodType(create,model)
