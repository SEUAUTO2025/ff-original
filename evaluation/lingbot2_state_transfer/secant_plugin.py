"""Per-keyframe low-rank secant fit from 16 spatial landmarks of its exact stage transition."""
from functools import partial
import importlib.util
from pathlib import Path
from types import MethodType

import torch

path = Path(__file__).with_name('plugin.py')
spec = importlib.util.spec_from_file_location('secant_transfer_base',path)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


class SecantTransfer(base.StageTransfer):
    def __init__(self, intervals):
        super().__init__(intervals,'secant')
        self.landmarks = None
        self.eye = None

    def finish(self,layer,y):
        if layer not in self.ends:
            return
        start = self.ends[layer]
        anchor = self.entry.pop(start)
        delta = (y[:,-1:] - anchor).to(torch.bfloat16).contiguous()
        xp = anchor[0,0,5:]
        if self.landmarks is None:
            self.landmarks = torch.linspace(0,len(xp)-1,16,device=xp.device).long()
            self.eye = torch.eye(16,device=xp.device)
        # Estimate the change in the stage residual across spatial patches
        # on this exact commit only. Centering yields at most rank 15.
        with torch.autocast(xp.device.type,enabled=False):
            xc = xp.index_select(0,self.landmarks).float()
            xc = xc - xc.mean(dim=0)
            dc = delta[0,0,5:].index_select(0,self.landmarks).float()
            dc = dc - dc.mean(dim=0)
            gram = xc @ xc.T
            ridge = (torch.trace(gram)*(.001/15)).clamp_min(1.e-8)
            # check_errors=False prevents a device sync at every commit.
            right, _ = torch.linalg.solve_ex(gram + ridge*self.eye, dc, check_errors=False)
        self.examples[start]=(anchor,delta,xc.T.to(torch.bfloat16).contiguous(),right.to(torch.bfloat16))

    def predict(self,layer,x):
        if layer not in self.starts:
            return x
        anchor,delta,left,right = self.examples[layer]
        # Use the exact residual from the same token as the base value; add
        # a feature-conditioned update only for spatial patches.
        correction = ((x[0,0,5:]-anchor[0,0,5:]).to(left.dtype) @ left) @ right
        patch = x[0,0,5:] + delta[0,0,5:].to(x.dtype) + correction.to(x.dtype)
        special = x[0,0,:5] + delta[0,0,:5].to(x.dtype)
        return torch.cat((special,patch),dim=0)[None,None]


def install(model,variant):
    fast = variant.startswith('fast_')
    if fast:
        variant = variant.removeprefix('fast_')
    mode,number=variant.split('_')
    if mode!='secant':
        raise ValueError(variant)
    intervals={'4':[(6,9)],'2':[(7,8)],'8':[(6,9),(12,15)]}[number]
    model.local_layers=[]
    model.cache_factory=partial(base.shadow.SpatialCache,'sample',recent=16,tile=(2,2),retain_full_history=True)
    if fast:
        import sys
        sys.path.insert(0,str(base.ROOT/'evaluation/lingbot2_fast'))
        from cache import FastCache
        model.cache_factory=partial(FastCache,recent=8,tile=(2,2),reorder=False)
    def create(instance,**kwargs):
        if instance._stream is not None:
            raise RuntimeError('close existing stream')
        stream=base.TransferStream(instance,mode='bracket_se3',**kwargs)
        stream.stage_transfer=SecantTransfer(intervals)
        instance._stream=stream
        return stream
    model.create_stream=MethodType(create,model)
