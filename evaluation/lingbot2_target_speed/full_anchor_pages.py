"""Keep the original scale-setting anchor rays, then run every subsequent frame at low resolution."""
from functools import partial
from math import ceil, gcd, log, sqrt
from types import MethodType

import torch
import triton
import triton.language as tl

from grid import GridStream, Stream


@triton.jit(do_not_specialize=['first_page','tail'])
def _store(K,V,pool,first_page,tail,
           K0:tl.constexpr,K1:tl.constexpr,K2:tl.constexpr,
           V0:tl.constexpr,V1:tl.constexpr,V2:tl.constexpr,
           PATCH:tl.constexpr,PAGE:tl.constexpr,SPECIAL:tl.constexpr,SPEC_PAGE:tl.constexpr,
           HEADS:tl.constexpr,DIM:tl.constexpr,PACKED:tl.constexpr,BLOCK:tl.constexpr):
    token=tl.program_id(0)
    feature=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    head,dim=feature//DIM,feature%DIM
    if PACKED:
        source=token
    else:
        source=tl.where(token<PATCH,token+SPECIAL,token-PATCH)
    key=tl.load(K+source*K0+head*K1+dim*K2,feature<HEADS*DIM)
    value=tl.load(V+source*V0+head*V1+dim*V2,feature<HEADS*DIM)
    tail_pos=tail+token-PATCH
    page=tl.where(token<PATCH,first_page+token//PAGE,SPEC_PAGE+tail_pos//PAGE)
    offset=tl.where(token<PATCH,token%PAGE,tail_pos%PAGE)
    dest=pool+((page*2*PAGE+offset)*HEADS*DIM+feature)
    tl.store(dest,key,feature<HEADS*DIM)
    tl.store(dest+PAGE*HEADS*DIM,value,feature<HEADS*DIM)


class Layout:
    def __init__(self,fine,live,scale,window,capacity,special):
        self.page=gcd(fine,live)
        self.scale=scale
        self.window=min(window,capacity-scale)
        self.fine=fine//self.page
        self.live=live//self.page
        self.special=special
        self.tail=scale*self.fine+(self.window+1)*self.live
        self.pages=self.tail+ceil((capacity+1)*special/self.page)

    def first(self,i):
        if i<self.scale:
            return i*self.fine
        return self.scale*self.fine+((i-self.scale)%(self.window+1))*self.live

    def reading(self,i):
        assert i>=self.scale
        pages=list(range(self.scale*self.fine))
        for t in range(max(self.scale,i-self.window+1),i+1):
            p=self.first(t)
            pages.extend(range(p,p+self.live))
        num=(i+1)*self.special
        pages.extend(range(self.tail,self.tail+ceil(num/self.page)))
        return pages,(num-1)%self.page+1


class AnchorPool:
    def __init__(self,live,balanced,*,layers,heads,dim,patches,scale,window,capacity,device,
                 special=5,dtype=torch.bfloat16,offload_kv=False):
        import flashinfer
        if offload_kv or live>=patches or window<1 or capacity<=scale:
            raise ValueError('Expected a GPU pool and a finer initialization grid')
        self.fine,self.low=patches,live
        self.layout=Layout(patches,live,scale,window,capacity,special)
        self.dtype,self.heads,self.dim=dtype,heads,dim
        self.capacity,self.layers=capacity,layers
        self.device=device
        self.count=0
        self.pending=None
        self.planned=None
        self.pool=[torch.empty((self.layout.pages,2,self.layout.page,heads,dim),dtype=dtype,device=device)
                   for _ in range(layers)]
        self.workspace=torch.empty(64<<20,dtype=torch.uint8,device=device)
        opts={}
        self.run_args=()
        if balanced:
            from ray_mass import _kernel_args
            opts['jit_args']=_kernel_args(dim)
            # Installed FA2 applies its LogitsTransform before the attention scale.
            self.run_args=(0,patches*scale,sqrt(dim)*log(live/patches),1/sqrt(dim))
        self.wrapper=flashinfer.BatchPrefillWithPagedKVCacheWrapper(self.workspace,kv_layout='NHD',backend='fa2',**opts)

    def begin(self):
        if self.pending is not None or self.count>=self.capacity:
            raise RuntimeError('Invalid cache transaction')
        if self.count>=self.layout.scale and self.planned!=self.count:
            pages,last=self.layout.reading(self.count)
            args=[torch.tensor(x,dtype=torch.int32,device=self.device) for x in
                  ([0,self.low+self.layout.special],[0,len(pages)],pages,[last])]
            self.wrapper.plan(*args,self.heads,self.heads,self.dim,self.layout.page,causal=False,
                              pos_encoding_mode='NONE',q_data_type=self.dtype,kv_data_type=self.dtype)
            self.planned=self.count
        self.pending=set()

    def write(self,layer,k,v,packed=False):
        patches=self.fine if self.count<self.layout.scale else self.low
        if self.pending is None or layer in self.pending:
            raise RuntimeError('Invalid write')
        if packed:
            k,v=k[0].transpose(0,1),v[0].transpose(0,1)
        if k.shape!=v.shape or k.shape[0]!=patches+self.layout.special:
            raise ValueError(f'Wrong patch count {k.shape[0]} for {patches}')
        n=self.layout.special
        _store[(patches+n,triton.cdiv(self.heads*self.dim,256))](
            k,v,self.pool[layer],self.layout.first(self.count),self.count*n,*k.stride(),*v.stride(),
            patches,self.layout.page,n,self.layout.tail,self.heads,self.dim,packed,256)
        self.pending.add(layer)

    def write_packed(self,layer,k,v):
        self.write(layer,k,v,True)

    def run(self,layer,q):
        if layer not in self.pending or self.planned!=self.count:
            raise RuntimeError('Query before write')
        return self.wrapper.run(q.contiguous(),self.pool[layer],*self.run_args)

    def commit(self):
        if self.pending is None or len(self.pending)!=self.layers:
            raise RuntimeError('Incomplete cache transaction')
        self.count+=1
        self.pending=None

    def rollback(self):
        self.pending=None


class AnchorStream(GridStream):
    def _online(self,frame,*,persistent):
        if not self.ready:
            return Stream._online(self,frame,persistent=persistent)
        return super()._online(frame,persistent=persistent)


def install(model,name):
    mode,w=name.split('_')
    if mode not in ('balanced','full'):
        raise ValueError(name)
    low={384:(224,384),448:(256,448)}[int(w)]
    model.local_layers=[]
    model.cache_factory=partial(AnchorPool,(low[0]//16)*(low[1]//16),mode=='balanced')
    def create(owner,**kw):
        if owner._stream is not None:
            raise RuntimeError('Active stream')
        owner._stream=AnchorStream(owner,low_hw=low,mixed=False,**kw)
        return owner._stream
    model.create_stream=MethodType(create,model)
    return model
