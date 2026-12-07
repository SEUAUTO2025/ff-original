"""Compute sparse transient queries and reconstruct their within-cell variation from the latest commit."""
from functools import partial
from pathlib import Path
import sys
from types import MethodType
import torch
import triton
import triton.language as tl

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'evaluation/lingbot2_shadow_fix'))
import importlib.util
spec=importlib.util.spec_from_file_location('shadow_transport_base', ROOT/'evaluation/lingbot2_shadow_fix/plugin.py')
shadow=importlib.util.module_from_spec(spec)
spec.loader.exec_module(shadow)
from caches import SpatialCache

@triton.jit
def _lift(S, A, Q, AQ, Y, H:tl.constexpr, D:tl.constexpr, STRIDE:tl.constexpr, GATE:tl.constexpr):
    # Learned attention outputs are interpolated in image space per head.
    p=tl.program_id(0)
    h=tl.program_id(1)
    d=tl.arange(0,D)
    hd=h*D+d
    patch=tl.minimum(p,575)
    y=patch//32
    x=patch%32
    y0=y//STRIDE
    y1=tl.minimum(y0+1,18//STRIDE-1)
    x0=x//2
    x1=tl.minimum(x0+1,15)
    a=(y%STRIDE)/STRIDE
    b=(x%2)*0.5
    u0=y0*16+x0
    u1=y0*16+x1
    u2=y1*16+x0
    u3=y1*16+x1
    if GATE:
        old=tl.load(A+p*H*D+hd).to(tl.float32)
        q=tl.load(Q+p*H*D+hd).to(tl.float32)
        aq=tl.load(AQ+p*H*D+hd).to(tl.float32)
        cos=tl.sum(q*aq,axis=0)*tl.rsqrt(tl.maximum(tl.sum(q*q,axis=0)*tl.sum(aq*aq,axis=0),1e-12))
        gain=tl.minimum(1.,tl.maximum(0.,cos)) 
        v0=tl.load(S+u0*H*D+hd).to(tl.float32)-gain*tl.load(A+(y0*STRIDE*32+x0*2)*H*D+hd)
        v1=tl.load(S+u1*H*D+hd).to(tl.float32)-gain*tl.load(A+(y0*STRIDE*32+x1*2)*H*D+hd)
        v2=tl.load(S+u2*H*D+hd).to(tl.float32)-gain*tl.load(A+(y1*STRIDE*32+x0*2)*H*D+hd)
        v3=tl.load(S+u3*H*D+hd).to(tl.float32)-gain*tl.load(A+(y1*STRIDE*32+x1*2)*H*D+hd)
        val=gain*old+(1-a)*((1-b)*v0+b*v1)+a*((1-b)*v2+b*v3)
    else:
        v0=tl.load(S+u0*H*D+hd).to(tl.float32)
        v1=tl.load(S+u1*H*D+hd).to(tl.float32)
        v2=tl.load(S+u2*H*D+hd).to(tl.float32)
        v3=tl.load(S+u3*H*D+hd).to(tl.float32)
        val=(1-a)*((1-b)*v0+b*v1)+a*((1-b)*v2+b*v3)
    if p>=576:
        val=tl.load(S+(18//STRIDE*16+p-576)*H*D+hd).to(tl.float32)
    tl.store(Y+p*H*D+hd,val)

class QueryCache(SpatialCache):
    def __init__(self,stride,gate,**kw):
        super().__init__('sample',recent=16,retain_full_history=True,**kw)
        self.stride=stride
        self.gate=gate
        self.rows=torch.cat([torch.arange(576,device=self.device).view(18,32)[::stride,::2].flatten(),torch.arange(576,581,device=self.device)])
        self.old_q={}
        self.old_out={}
        self.planned=None

    def begin(self):
        n=self.count
        # Before the first post-prefix commit there are no anchor responses yet.
        sparse=self.sampled_read and bool(self.old_q)
        if self.planned==(n,sparse,self.sampled_read):return
        self.sparse=sparse
        from math import ceil
        pages=[]
        for i in [*range(min(n+1,8)),*range(max(8,n-self.window+1),n+1)]:
            if self.sampled_read and i>=8 and i<=n-self.recent:
                pages.append(self.reduced_slot(i))
            else:
                s=self.full_slot(i)
                pages.extend(range(s,s+self.full_pages))
        t=(n+1)*5
        pages.extend(range(self.special_start,self.special_start+ceil(t/self.page_size)))
        def ptr(x):return torch.tensor(x,device=self.device,dtype=torch.int32)
        self.wrapper.plan(ptr([0,len(self.rows) if sparse else 581]),ptr([0,len(pages)]),ptr(pages),ptr([t%self.page_size or self.page_size]),
                          self.heads,self.heads,self.dim,self.page_size,q_data_type=self.dtype,kv_data_type=self.dtype)
        self.planned=(n,sparse,self.sampled_read)

    def run(self,layer,q):
        q=q.contiguous()
        if not self.sparse:
            out=super().run(layer,q)
            if not self.sampled_read:
                self.old_q[layer]=q.clone()
                self.old_out[layer]=out.clone()
            return out
        sampled=super().run(layer,q.index_select(0,self.rows))
        result=torch.empty_like(q)
        _lift[(581,self.heads)](sampled,self.old_out[layer],q,self.old_q[layer],result,self.heads,self.dim,self.stride,self.gate)
        return result

class QueryStream(shadow.ReadoutStream):
    @torch.inference_mode()
    def online(self,frame,*,persistent=True):
        # Bracket correction applies as soon as a query is sparse.
        previous=self._count
        if self._paged is not None:self._paged.sampled_read=not persistent
        pred=shadow.Stream.online(self,frame,persistent=persistent)
        self.correct.update(pred,persistent,previous>8)
        return pred

def install(model,variant):
    configs={'half':(1,True),'quarter':(2,True),'quarter_plain':(2,False)}
    stride,gate=configs[variant]
    model.local_layers=[]
    model.cache_factory=partial(QueryCache,stride,gate)
    def create(instance,**kw):
        if instance._stream is not None: raise RuntimeError('stream active')
        instance._stream=QueryStream(instance,mode='bracket_se3',**kw)
        return instance._stream
    model.create_stream=MethodType(create,model)
