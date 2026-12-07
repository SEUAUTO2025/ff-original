"""Use committed multigrid detail measurements at intermediate geometry stages."""
from types import MethodType

import torch
import torch.nn.functional as F

from multigrid_trunk import MultigridStream, cache_for_grid


class Observations:
    skipped=frozenset()

    def __init__(self, grid, interval, model, guide):
        self.grid=grid
        self.first,self.last=interval
        self.guide=guide
        self.bank={}
        self.recording=False
        taps={i for i in (4,11,17,23) if self.first<=i<=self.last}
        self.ends=taps|{self.last}
        self.hooks=[]
        for layer in sorted(taps):
            def tap(block,inputs,output,layer=layer):
                if self.recording:
                    self.store((layer,True),output[-1:].unsqueeze(0))
            self.hooks.append(model._native.aggregator.frame_blocks[layer].register_forward_hook(tap))

    def begin(self,layer,tokens):
        if layer!=self.first:
            return
        self.recording=True
        anchor=tokens[:,-1:].contiguous().clone()
        self.anchor=anchor
        self.coarse=anchor.index_select(2,self.grid.index)
        self.weights=self.grid.coefficients(anchor,self.coarse,self.guide)
        self.keys=F.normalize(anchor[0,0,5:,::16].float(),dim=-1).to(torch.bfloat16)
        self.bank={}

    def finish(self,layer,tokens):
        if self.recording and layer in self.ends:
            self.store((layer,False),tokens[:,-1:])
        if layer==self.last:
            self.recording=False
            self.anchor=self.coarse=self.weights=None

    def store(self,key,actual):
        sampled=actual.index_select(2,self.grid.index)
        low=self.grid.lift(self.anchor,self.coarse,sampled,self.weights,True)
        self.bank[key]=(actual[0,0,5:]-low[0,0,5:]).to(torch.bfloat16).contiguous()

    def close(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        self.bank.clear()


class MemoryStream(MultigridStream):
    def __init__(self,model,mode,**kwargs):
        super().__init__(model,**kwargs)
        self.mode=mode
        self.stage_transfer=Observations(self.lattice,self.interval,model,self.guided)
        h,w=self.lattice.h,self.lattice.w
        device=model.device
        y,x=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
        y,x=y.flatten(),x.flatten()
        support=[]
        bias=[]
        for dy in range(-2,3):
            for dx in range(-2,3):
                support.append((y+dy).clamp(0,h-1)*w+(x+dx).clamp(0,w-1))
                bias.append(-.012*(dy*dy+dx*dx))
        self.support=torch.stack(support,1)
        self.distance_bias=torch.tensor(bias,device=device)
        self.identity=torch.arange(h*w,device=device)
        self.active=torch.ones(h*w,device=device)
        self.active[self.lattice.index[5:]-5]=0.

    def enter_segment(self,tokens):
        fine,coarse,weights=super().enter_segment(tokens)
        ref=self.stage_transfer
        current=F.normalize(fine[0,0,5:,::16].float(),dim=-1)
        if self.mode=='static':
            matched=self.identity
            cosine=(current*ref.keys.float()).sum(1)
        else:
            cosine=(current[:,None,:]*ref.keys[self.support].float()).sum(-1)
            position=(cosine+self.distance_bias[None,:]).argmax(1,keepdim=True)
            matched=self.support.gather(1,position)[:,0]
            cosine=cosine.gather(1,position)[:,0]
        self.match=matched
        self.confidence=((cosine-.4)/.5).clamp(0.,1.)*self.active
        return fine,coarse,weights

    def lift_at(self,layer,local,fine,coarse,updated,weights):
        value=super().lift_at(layer,local,fine,coarse,updated,weights)
        residual=self.stage_transfer.bank[(layer,local)][self.match].to(value.dtype)
        value[0,0,5:]+=self.confidence[:,None].to(value.dtype)*residual
        return value

    def close(self):
        self.stage_transfer.close()
        super().close()


def install(model,name):
    mode,width=name.split('_')
    if mode not in ('static','track','halftrack','widetrack'):
        raise ValueError(name)
    hw={512:(288,512),448:(256,448),384:(224,384)}[int(width)]
    model.local_layers=[]
    model.cache_factory=cache_for_grid
    def create(owner,**kw):
        if owner._stream is not None:
            raise RuntimeError('Active stream')
        interval=(2,22) if mode=='widetrack' else (5,20)
        step=1 if mode=='halftrack' else 2
        owner._stream=MemoryStream(owner,mode=mode,low_hw=hw,interval=interval,sy=step,sx=2,
                                   guided=True,detail=True,**kw)
        return owner._stream
    model.create_stream=MethodType(create,model)
    return model
