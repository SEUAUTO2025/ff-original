"""Keep a consistent coarse map; an occasional fine neural reader borrows it without writing."""
import copy
from functools import partial
from types import MethodType
import numpy as np
import torch
from torch.nn import functional as F

from grid import SIZES, Stream, restore_grid, representative_ids
from paired_probe import PairedProbe, snapshot
from lingbot_map2.layers.flashinfer_cache import PagedKVCache


class FineReaderCache(PagedKVCache):
    def __init__(self,grid,**kw):
        super().__init__(**kw)
        self.fine_read=False
        self.sample=representative_ids((18,32),grid,self.device)
        fine_ptr=torch.tensor([0,581],dtype=torch.int32,device=self.device)
        normal_plan=self.wrapper.plan
        def plan(ptr,*rest,**kwargs):
            return normal_plan(fine_ptr if self.fine_read else ptr,*rest,**kwargs)
        self.wrapper.plan=plan

    def write(self,layer,k,v):
        if self.fine_read:
            k=k.index_select(0,self.sample)
            v=v.index_select(0,self.sample)
        return super().write(layer,k,v)


class ProbedCoarseStream(Stream):
    def __init__(self,owner,*,width,mode,period,**kw):
        super().__init__(owner,**kw)
        self.owner=owner
        self.coarse=copy.copy(owner)
        self.low_hw=SIZES[width]
        self.coarse.height,self.coarse.width=self.low_hw
        self.coarse._stream=self
        self.period=period
        self.mode=mode
        self.region_prior=None
        self.adapter=PairedProbe(self,'field',period)

    def coarse_step(self,rgb,persistent):
        low=F.interpolate(rgb[0],self.low_hw,mode='bilinear',align_corners=False,antialias=True)
        self.model=self.coarse
        try:
            pred=Stream._online(self,low[None],persistent=persistent)
        finally:
            self.model=self.owner
        return restore_grid(pred,self.low_hw,(self.owner.height,self.owner.width))

    def _online(self,frame,*,persistent):
        rgb=self.owner.prepare(frame)
        sampled=persistent and self.ready and ((self._count-8)%self.period==0)
        high=None
        if sampled:
            self._paged.fine_read=True
            try:
                high=Stream._online(self,rgb,persistent=False)
                # Retain only owned outputs across the second pass through compiled layers.
                high={k:(v.copy() if isinstance(v,np.ndarray) else v.clone()) for k,v in high.items()}
            finally:
                self._paged.rollback()
                self._paged.fine_read=False
            if self.owner._compiled is not None:torch.compiler.cudagraph_mark_step_begin()
        pred=self.coarse_step(rgb,persistent)
        if pred is None:return None
        if sampled:
            self.adapter.observe(snapshot(pred),high)
            self.adapter.stats['paired_probes']+=1
        if self.adapter.reference is None:return pred
        if self.mode=='scaled':
            z=torch.as_tensor(pred['depth'])
            bias=self.adapter.reference['global_bias']
            fresh=z*bias.exp()
            pred['depth']=fresh.numpy() if isinstance(pred['depth'],np.ndarray) else fresh
        elif self.mode=='field':
            cam=torch.as_tensor(pred['poses_c2w'][-1])
            intr=torch.as_tensor(pred['intrinsics'][-1])
            z=torch.as_tensor(pred['depth'])
            bias=self.adapter.transported_bias(pred,cam,intr).reshape_as(z[-1:])
            fresh=z*bias.exp()
            pred['depth']=fresh.numpy() if isinstance(pred['depth'],np.ndarray) else fresh
        elif self.mode=='joint':
            pred=self.adapter.correct(pred)
        return pred


def install(model,name):
    mode,width,period=name.split('_')
    width,period=int(width),int(period)
    if mode not in ('scaled','field','joint') or period<=0:
        raise ValueError(name)
    grid=tuple(v//16 for v in SIZES[width])
    model.local_layers=[]
    model.cache_factory=partial(FineReaderCache,grid)
    def create(owner,**kw):
        if owner._stream is not None:raise RuntimeError('stream active')
        owner._stream=ProbedCoarseStream(owner,width=width,mode=mode,period=period,**kw)
        return owner._stream
    model.create_stream=MethodType(create,model)
