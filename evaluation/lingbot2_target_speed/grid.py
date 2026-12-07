"""Compare reduced spatial computation at all arrivals or only between full state updates."""
import copy
from functools import partial
from pathlib import Path
import sys
from types import MethodType

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'acc-research/experiments/lingbot2_history'))
from stream import Stream
from lingbot_map2.layers.flashinfer_cache import PagedKVCache

# Width and height are aligned to the checkpoint's 16-pixel patches.
SIZES = {384: (224,384), 320: (176,320), 256: (144,256)}


def representative_ids(high_hw, low_hw, device):
    """Nearest high-resolution patch center for each low grid cell."""
    hy, hx = high_hw
    ly, lx = low_hw
    y = ((2*torch.arange(ly,device=device)+1)*hy)//(2*ly)
    x = ((2*torch.arange(lx,device=device)+1)*hx)//(2*lx)
    return torch.cat((torch.arange(5,device=device), (5+y[:,None]*hx+x[None,:]).flatten()))


class PairedGridCache:
    dtype = torch.bfloat16

    def __init__(self, low_hw, high_hw, **kwargs):
        assert high_hw[0]*high_hw[1] == kwargs['patches']
        self.full = PagedKVCache(**kwargs)
        self.low = PagedKVCache(**dict(kwargs, patches=low_hw[0]*low_hw[1]))
        self.read_low = False
        self.sample = representative_ids(high_hw, low_hw, kwargs['device'])

    def begin(self):
        if not self.read_low:
            self.full.begin()
        self.low.begin()

    def write(self, layer, k, v):
        if not self.read_low:
            self.full.write(layer,k,v)
            k = k.index_select(0,self.sample)
            v = v.index_select(0,self.sample)
        self.low.write(layer,k,v)

    def run(self, layer, q):
        return (self.low if self.read_low else self.full).run(layer,q)

    def commit(self):
        assert not self.read_low
        self.full.commit()
        self.low.commit()

    def rollback(self):
        self.full.rollback()
        self.low.rollback()


def restore_grid(pred, low_hw, high_hw):
    if pred is None:
        return None
    for name in ('depth','depth_conf'):
        if name not in pred: continue
        a=pred[name]
        x=torch.as_tensor(a)
        if x.ndim==4 and x.shape[-1]==1:
            x=F.interpolate(x.permute(0,3,1,2),size=high_hw,mode='bilinear',align_corners=False).permute(0,2,3,1)
        elif x.ndim==3:
            x=F.interpolate(x[:,None],size=high_hw,mode='bilinear',align_corners=False)[:,0]
        else:
            raise ValueError(f'unexpected {name} image shape {x.shape}')
        pred[name]=x.numpy() if isinstance(a,np.ndarray) else x
    a=pred['intrinsics']
    K=torch.as_tensor(a).clone()
    K[...,0,:]*=high_hw[1]/low_hw[1]
    K[...,1,:]*=high_hw[0]/low_hw[0]
    pred['intrinsics']=K.numpy() if isinstance(a,np.ndarray) else K
    return pred


class GridStream(Stream):
    def __init__(self, model, *, low_hw, mixed, corrected=False, **kwargs):
        super().__init__(model, **kwargs)
        self.owner=model
        self.high_hw=(model.height,model.width)
        self.low_hw=low_hw
        self.mixed=mixed
        self.low_model=copy.copy(model)
        self.low_model.height, self.low_model.width=low_hw
        self.low_model._stream=self
        self.correction=None
        if corrected:
            import importlib.util
            spec=importlib.util.spec_from_file_location('grid_readout',ROOT/'evaluation/lingbot2_shadow_fix/plugin.py')
            module=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.correction=module.PoseCorrection('bracket_se3')

    def _online(self, frame, *, persistent):
        small=not self.mixed or not persistent
        if self.mixed and self._paged is not None:
            self._paged.read_low=small
        previous=self._count
        if small:
            if not torch.is_tensor(frame):frame=self.owner.prepare(frame)
            if frame.ndim==3:frame=frame[None,None]
            if frame.ndim==4:frame=frame[None]
            if frame.shape[:3] != (1,1,3) or tuple(frame.shape[-2:])!=self.high_hw:
                raise ValueError('Expected one full-resolution RGB frame')
            image=F.interpolate(frame[0],size=self.low_hw,mode='bilinear',align_corners=False,antialias=True)
            self.model=self.low_model
            try:
                pred=super()._online(image[None],persistent=persistent)
            finally:
                self.model=self.owner
            pred=restore_grid(pred,self.low_hw,self.high_hw)
        else:
            pred=super()._online(frame,persistent=persistent)
        if self.correction is not None:
            self.correction.update(pred,persistent,previous>=8)
        return pred


def install(model, name):
    """Call after load_model; public input and output stay in the original pixel grid."""
    mode, width=name.split('_')
    if mode not in ('mixed','bracket','uniform'):raise ValueError(name)
    low_hw=SIZES[int(width)]
    high_hw=(model.height,model.width)
    assert high_hw==(288,512)
    mixed=mode!='uniform'
    model.local_layers=[]
    model.cache_factory=partial(PairedGridCache,tuple(n//16 for n in low_hw),tuple(n//16 for n in high_hw)) if mixed else PagedKVCache
    model.metadata['grid_policy']=dict(mode=mode,inference_hw=list(low_hw),public_hw=list(high_hw))
    def create(owner, **kwargs):
        if owner._stream is not None:raise RuntimeError('Close the active stream first')
        owner._stream=GridStream(owner,low_hw=low_hw,mixed=mixed,corrected=mode=='bracket',**kwargs)
        return owner._stream
    model.create_stream=MethodType(create,model)
    return model
