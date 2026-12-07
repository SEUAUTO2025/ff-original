"""Use later RGB observations to check whether a measured resolution residual explains parallax."""
from functools import partial
from types import MethodType
import numpy as np
import torch
from torch.nn import functional as F

from grid import SIZES
from paired_probe import invert_pose, small_grid
from probe_memory import FineReaderCache, ProbedCoarseStream


class VerifiedReader(ProbedCoarseStream):
    def __init__(self,owner,*,strength,**kw):
        super().__init__(owner,mode='pass',**kw)
        self.strength=strength
        self.color_ref=None
        self.weights=None

    def _online(self,frame,*,persistent):
        rgb=self.owner.prepare(frame)
        before=self.adapter.stats['paired_probes']
        pred=super()._online(rgb,persistent=persistent)
        if pred is None or self.adapter.reference is None:return pred
        cam=torch.as_tensor(pred['poses_c2w'][-1]).float()
        intr=torch.as_tensor(pred['intrinsics'][-1]).float()
        color=F.interpolate(rgb[0].to(cam.device),size=(72,128),mode='area')
        ref=self.adapter.reference
        # The base class has just paired a fine and coarse read on the same input.
        if self.adapter.stats['paired_probes']>before:
            self.color_ref=color.clone()
            self.weights=None
        z=torch.as_tensor(pred['depth'])
        delta=self.adapter.transported_bias(pred,cam,intr)
        if self.strength=='flip':
            delta=delta.flip(-1)
        coarse=small_grid(z[-1])
        fields=torch.cat((torch.zeros_like(coarse),small_grid(delta)),dim=0)
        point_depth=(coarse*fields.exp()).reshape(2,1,-1)
        xy=(ref['pixels']-intr[:2,2:3])/intr.diagonal()[:2,None]
        rays=torch.cat((xy,torch.ones_like(xy[:1])),dim=0)
        rotation,translation=invert_pose(ref['cam'])
        rotated=(rotation @ cam[:3,:3]) @ rays
        xyz=rotated[None]*point_depth+(rotation @ cam[:3,3]+translation)[None,:,None]
        uv=ref['k'].diagonal()[None,:2,None]*xyz[:,:2]/xyz[:,2:3].clamp_min(1e-6)+ref['k'][None,:2,2:3]
        grid=torch.stack(((uv[:,0]-1.5)/254-1,(uv[:,1]-1.5)/142-1),dim=-1).reshape(2,72,128,2)
        views=F.grid_sample(self.color_ref.expand(2,-1,-1,-1),grid,padding_mode='border',align_corners=True)
        valid=(grid.abs().amax(-1)<.98).all(0)&(xyz[:,2].amin(0).reshape(72,128)>0)
        # Use only common valid support. A small baseline gives nearly identical hypotheses.
        err=(views-color).abs().mean(1).clamp(max=.20)*valid
        win=F.avg_pool2d((err[0]-err[1])[None,None],(12,16))
        count=F.avg_pool2d(valid[None,None].float(),(12,16))
        signal=(win/count.clamp_min(.05)).clamp(-.02,.02)
        # Public RGB and estimated depth are the only observations in this online update.
        self.weights=signal if self.weights is None else .65*self.weights+.35*signal
        gate=(.5+self.weights*170).clamp(0,1)
        gate=F.interpolate(gate,size=(288,512),mode='bilinear',align_corners=False)
        out=z*(gate*delta).exp().reshape_as(z)
        pred['depth']=out.numpy() if isinstance(pred['depth'],np.ndarray) else out
        return pred


def install(model,name):
    strength,width,period=name.split('_')
    if strength not in ('real','flip'):raise ValueError(strength)
    width,period=int(width),int(period)
    model.local_layers=[]
    model.cache_factory=partial(FineReaderCache,tuple(v//16 for v in SIZES[width]))
    def create(owner,**kw):
        if owner._stream is not None:raise RuntimeError('stream active')
        owner._stream=VerifiedReader(owner,width=width,strength=strength,period=period,**kw)
        return owner._stream
    model.create_stream=MethodType(create,model)
