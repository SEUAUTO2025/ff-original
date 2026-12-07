"""Use a single consistent neural grid for pose and persistent K/V through the entire stream."""
import copy
from functools import partial
from types import MethodType

import torch
from torch.nn import functional as F

from grid import SIZES, Stream, restore_grid
from neural_tiles import BUDGET, NeuralTileStream, isolated_attention
from lingbot_map2.layers.flashinfer_cache import PagedKVCache


class CoarseMemory(PagedKVCache):
    """The extra queries use their own output rows but never enter the K/V bank."""
    def __init__(self,extra,**kw):
        super().__init__(**kw)
        self.read_low=False
        self.context=self.patches+self.special
        ptr=torch.tensor([0,self.context+extra],device=self.device,dtype=torch.int32)
        plan_original=self.wrapper.plan
        def plan(q,*args,**opts):
            return plan_original(ptr if self.read_low else q,*args,**opts)
        self.wrapper.plan=plan

    def write(self,layer,k,v):
        return super().write(layer,k[:self.context],v[:self.context])


class SteadyStream(NeuralTileStream):
    def __init__(self,owner,**kw):
        super().__init__(owner,**kw)
        self.owner=owner
        self.coarse_model=copy.copy(owner)
        self.coarse_model.height,self.coarse_model.width=self.low_hw
        self.coarse_model._stream=self

    def _online(self,frame,*,persistent):
        if not persistent:
            return super()._online(frame,persistent=False)
        if self._paged is not None:
            self._paged.read_low=False
        rgb=self.owner.prepare(frame)
        coarse=F.interpolate(rgb[0],self.low_hw,mode='bilinear',align_corners=False,antialias=True)[None]
        self.model=self.coarse_model
        try:
            pred=Stream._online(self,coarse,persistent=True)
        finally:
            self.model=self.owner
        pred=restore_grid(pred,self.low_hw,(self.owner.height,self.owner.width))
        if pred is not None and self.route in ('policy','anchor'):
            d=self.owner.device
            self.anchor_rgb=rgb[0,-1:].to(d).clone()
            self.anchor_depth=torch.as_tensor(pred['depth'][-1],device=d).reshape(1,1,288,512).clone()
            self.anchor_conf=torch.as_tensor(pred['depth_conf'][-1],device=d).reshape(1,1,288,512).clone()
        return pred


def install(model,name):
    route,width=name.split('_')
    stages=5 if route.endswith('short') else 12 if route.endswith('mid') else 24
    route=route.removesuffix('short').removesuffix('mid')
    budget=int(route[-1]) if route[-1].isdigit() else BUDGET
    if route[-1].isdigit():route=route[:-1]
    if not 1<=budget<=BUDGET:raise ValueError(name)
    local_decoder=next((v for v in ('pair','crop','linear') if route.endswith(v)),None)
    if local_decoder:
        route=route.removesuffix(local_decoder)
    detail=route.endswith('detail')
    route=route.removesuffix('detail')
    if route not in ('policy','fixed','energy','anchor','cycle','coarse'):
        raise ValueError(name)
    width=int(width)
    hw=SIZES[width]
    context=5+(hw[0]//16)*(hw[1]//16)
    extras=0 if route=='coarse' else budget*12
    model.local_layers=[]
    model.cache_factory=partial(CoarseMemory,extras)
    agg=model._native.aggregator
    if extras:
        for block in agg.patch_embed.blocks:
            isolated_attention(block.attn,context,context+extras,True)
        for block in agg.frame_blocks:
            isolated_attention(block.attn,context,context+extras,False)
    def create(owner,**kw):
        if owner._stream is not None:raise RuntimeError('An active stream already owns the model')
        owner._stream=SteadyStream(owner,width=width,route=route,detail_only=detail,local_decoder=local_decoder,budget=budget,read_stages=stages,**kw)
        return owner._stream
    model.create_stream=MethodType(create,model)
