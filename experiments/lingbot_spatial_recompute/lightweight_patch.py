"""Add a fitted patch-local low-rank correction without evaluating a skipped native block."""
import re
from pathlib import Path
from types import MethodType

import torch
import differential

WEIGHTS=differential.ROOT / 'outputs/lingbot_spatial_recompute/cpu_local/weights.pt'


class CorrectedTransfer:
    def __init__(self, base, model, kind, rank):
        self.base=base
        self.starts=base.starts
        self.skipped=base.skipped
        self.end_to_start=base.ends
        source=torch.load(WEIGHTS,map_location='cpu',weights_only=True)
        self.weights={}
        self.offset=0 if kind=='read' else 1
        for layer in self.starts:
            l,r=source[layer,'already_read' if kind=='read' else 'unread']
            self.weights[layer]=(l[:,:rank].contiguous().to(model.device,torch.bfloat16),
                                 r[:rank].contiguous().to(model.device,torch.bfloat16))
        self.extra={}

    def begin(self,layer,x):
        self.base.begin(layer,x)

    def finish(self,layer,y):
        if layer in self.end_to_start:
            src=self.end_to_start[layer]
            x=self.base.entries[src]
            self.extra[src]=x[...,5:,self.offset::8].detach().to(torch.bfloat16).contiguous().clone()
        self.base.finish(layer,y)

    def predict(self,layer,x):
        ordinary=self.base.predict(layer,x)
        if layer not in self.starts:return ordinary
        left,right=self.weights[layer]
        ref=self.extra[layer]
        dx=x[...,5:,self.offset::8].to(torch.bfloat16)-ref
        residual=(dx@left)@right
        # Original camera and registers receive their identical baseline correction.
        return torch.cat((ordinary[...,:5,:],ordinary[...,5:,:]+residual.to(ordinary.dtype)),-2)


def install(model,name):
    mode=re.fullmatch(r'(read|unread)(8|16|32)_(first|two|all)_512',name)
    if mode is None or (model.width,model.height)!=(512,288):raise ValueError(name)
    kind,rank,stages=mode.groups()
    differential.install(model,f'temporal_{stages}_512')
    create_base=model.create_stream
    def create(owner,**kwargs):
        stream=create_base(**kwargs)
        stream.stage_transfer=CorrectedTransfer(stream.stage_transfer,owner,kind,int(rank))
        return stream
    model.create_stream=MethodType(create,model)
    return model
