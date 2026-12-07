"""Decouple the angular support of each observed patch from the persistent token lattice."""
from types import MethodType

import torch
from torch.nn import functional as F

from fast_region import activate
from grid import GridStream, SIZES, Stream, restore_grid
from lingbot_map2.layers.flashinfer_cache import PagedKVCache


class ApertureStream(GridStream):
    def __init__(self, model, mode, width, **kwargs):
        super().__init__(model, low_hw=SIZES[width], mixed=False, **kwargs)
        self.mode = mode
        self.previous = self.penultimate = self.reference = None
        self.step = 0
        h, w = self.low_hw
        gy, gx = torch.meshgrid(torch.arange(h//16,device=model.device),torch.arange(w//16,device=model.device),indexing='ij')
        self.centers = torch.stack(((gx+.5)*512/(w//16)-.5,(gy+.5)*288/(h//16)-.5),-1)
        self.stride = torch.tensor((512/(w//16),288/(h//16)),device=model.device)
        dy,dx = torch.meshgrid(torch.arange(16,device=model.device)-7.5,torch.arange(16,device=model.device)-7.5,indexing='ij')
        self.within = torch.stack((dx,dy),-1)
        self.phase_signs = self.centers.new_tensor([[1,1],[-1,1],[-1,-1],[1,-1]])
        self.parity = (2*(gy%2)+gx%2).long()
        self.anchor_clock = 0
        self.basis=torch.stack((torch.ones_like(dx),dx,dy),-1).reshape(256,3)
        self.basis=F.normalize(self.basis,dim=0)

    def offsets(self):
        if self.mode not in ('cycle','adaptive','aligned','interlace'):
            return self.centers.new_zeros(1,1,2)
        gap = (self.stride-16)*.5
        if self.mode in ('cycle','interlace') or self.reference is None or self.previous is None:
            return self.phase_signs[(self.parity+self.anchor_clock)%4]*gap
        ref_pose,k,z = self.reference
        pose = self.previous
        if self.penultimate is not None:
            pose = self.previous @ torch.linalg.solve(self.penultimate, self.previous)
        r = ref_pose[:3,:3].T @ pose[:3,:3]
        t = ref_pose[:3,:3].T @ (pose[:3,3]-ref_pose[:3,3])
        xyz = torch.cat(((self.centers-k[:2,2])/k.diagonal()[:2],torch.ones_like(z)[...,None]),-1)*z[...,None]
        old = xyz @ r.T + t
        uv = old[...,:2]/old[...,2:].clamp_min(.001)*k.diagonal()[:2]+k[:2,2]
        phase = (uv-self.centers)/self.stride
        signed = torch.remainder(phase+.5,1)-.5
        # Move toward the least-covered or most-supported phase of the old angular lattice.
        if self.mode=='aligned':
            return (-signed*self.stride).maximum(-gap).minimum(gap)
        tie = self.phase_signs[(self.parity+self.anchor_clock)%4]
        sign = torch.where(signed.abs()<.03,tie,torch.sign(signed))
        return sign*((.5-signed.abs())*self.stride).minimum(gap)

    def sample(self,rgb,persistent):
        if self.mode in ('writes','reads','interlace') and ((self.mode=='reads')==persistent):
            return F.interpolate(rgb,self.low_hw,mode='bilinear',align_corners=False,antialias=True)
        offset=self.offsets()
        pitch=1.0 if self.mode!='wide' else 1.12
        coords=self.centers[:,:,None,None,:]+offset[:,:,None,None,:]+self.within*pitch
        coords=coords.permute(0,2,1,3,4).reshape(*self.low_hw,2)
        grid=(coords+.5)*coords.new_tensor([2/512,2/288])-1
        sight=F.grid_sample(rgb,grid[None],mode='bilinear',padding_mode='border',align_corners=False)
        if self.mode not in ('center','wide'):
            context=F.interpolate(rgb,self.low_hw,mode='bilinear',align_corners=False,antialias=True)
            if self.mode=='antialias':return context
            if self.mode in ('moment','interlace','ac'):
                gh,gw=self.centers.shape[:2]
                difference=(sight-context).reshape(3,gh,16,gw,16).permute(1,3,0,2,4).reshape(gh,gw,3,256)
                basis=self.basis[:,:1] if self.mode=='ac' else self.basis
                remainder=difference-(difference@basis)@basis.T
                residual=remainder.reshape(gh,gw,3,16,16).permute(2,0,3,1,4).reshape_as(context)
                return (context+.5*residual).clamp(0,1)
            return .5*(sight+context)
        return sight

    def _online(self,frame,*,persistent):
        rgb=self.owner.prepare(frame)
        observed=self.sample(rgb[0],persistent)
        self.model=self.low_model
        try:
            pred=Stream._online(self,observed[None],persistent=persistent)
        finally:
            self.model=self.owner
        self.step+=1
        if persistent:self.anchor_clock+=1
        pred=restore_grid(pred,self.low_hw,self.high_hw)
        if pred is not None and self.mode in ('adaptive','aligned'):
            p=pred['poses_c2w'][-1].reshape(4,4).to(self.owner.device).clone()
            self.penultimate,self.previous=self.previous,p
            if persistent:
                z=pred['depth'][-1].reshape(1,1,288,512).to(self.owner.device)
                z=F.interpolate(z,size=self.centers.shape[:2],mode='area')[0,0]
                self.reference=(p,pred['intrinsics'][-1].reshape(3,3).to(self.owner.device).clone(),z)
        return pred


def install(model,name):
    mode,width=name.split('_')
    if mode not in ('center','wide','blend','cycle','adaptive','aligned','antialias',
                    'moment','ac','writes','reads','interlace'):raise ValueError(name)
    model.local_layers=[]
    model.cache_factory=lambda **kw:activate(PagedKVCache(**kw))
    def create(owner,**kw):
        if owner._stream is not None:raise RuntimeError('An active stream already owns the model')
        owner._stream=ApertureStream(owner,mode,int(width),**kw)
        return owner._stream
    model.create_stream=MethodType(create,model)
