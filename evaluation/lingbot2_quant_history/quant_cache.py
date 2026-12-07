"""BF16 spatial representatives and per-token/head INT8 residual patch storage."""
import math
from pathlib import Path
import sys

import flashinfer
import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'evaluation/lingbot2_fast'))
from cache import _write_page


@triton.jit(do_not_specialize=['frame_page','old'])
def _age(P, Q, S, frame_page, old, NP:tl.constexpr, BASE:tl.constexpr, OLD_N:tl.constexpr,
         PAGE:tl.constexpr, DY:tl.constexpr, DX:tl.constexpr,H:tl.constexpr,D:tl.constexpr,
         VEC:tl.constexpr):
    hd=tl.program_id(0)*VEC+tl.arange(0,VEC)
    b=tl.program_id(1); l=tl.program_id(2)
    token, head = hd//H, hd%H
    y,x=token//32,token%32
    phase=y%DY*DX+x%DX
    rank=y//DY*(32//DX)+x//DX
    dimension=tl.arange(0,D)[None,:]
    ptr = P + (((((l*NP + frame_page + token//PAGE)*2+b)*PAGE+token%PAGE)*H+head)*D)[:,None]+dimension
    value = tl.load(ptr, token[:,None]<576,0)
    # Copy representatives exactly. Quantize only the remaining phases.
    repr_ptr=P+(((((l*NP+BASE+old)*2+b)*PAGE+rank)*H+head)*D)[:,None]+dimension
    tl.store(repr_ptr,value,((token<576)&(phase==0))[:,None])
    x32=value.to(tl.float32)
    peak=tl.max(tl.abs(x32),1)
    # Preserve tiny BF16 vectors. BF16 scales have the full exponent range.
    scale=tl.where(peak>0,tl.div_rn(peak,127.0),1.0).to(tl.bfloat16)
    q=tl.extra.cuda.libdevice.rint(tl.div_rn(x32,scale.to(tl.float32)[:,None]))
    nq=576-PAGE
    serial = rank*(DY*DX-1)+phase-1
    loc=(((l*OLD_N+old)*2+b)*nq+serial)*H+head
    selected=(token<576)&(phase!=0)
    tl.store(Q+loc[:,None]*D+dimension,tl.maximum(-127.,tl.minimum(127.,q)).to(tl.int8),selected[:,None])
    tl.store(S+loc,scale,selected)


@triton.jit
def _restore(P,Q,S,out,M,BASE:tl.constexpr,PAGE:tl.constexpr,
             DY:tl.constexpr,DX:tl.constexpr,H:tl.constexpr,D:tl.constexpr,BLOCK:tl.constexpr):
    # Each block covers one page+bank only. Its full vs. quantized source
    # dispatch is uniform across threads. Incomplete special tails are invisible.
    page=tl.program_id(0)
    b=tl.program_id(1)
    f=tl.program_id(2)*BLOCK+tl.arange(0,BLOCK)
    pos, feature=f//(H*D),f%(H*D)
    mapped=tl.load(M+page)
    if mapped >= 0:
        value=tl.load(P+(mapped*2+b)*PAGE*H*D+f,f<PAGE*H*D,0)
    else:
        src=-mapped-1
        old, part=src//(DY*DX),src%(DY*DX)
        token=part*PAGE+pos
        y,x=token//32,token%32
        phase=y%DY*DX+x%DX
        rank=y//DY*(32//DX)+x//DX
        dense_idx=(((BASE+old)*2+b)*PAGE+rank)*H*D+feature
        rep=tl.load(P+dense_idx,(f<PAGE*H*D)&(phase==0),0)
        serial = rank*(DY*DX-1)+phase-1
        h,d=feature//D,feature%D
        loc=((old*2+b)*(576-PAGE)+serial)*H+h
        active=(f<PAGE*H*D)&(phase!=0)
        q=tl.load(Q+loc*D+d,active,0)
        scale=tl.load(S+loc,active,0)
        value=tl.where(phase==0,rep,(q.to(tl.float32)*scale.to(tl.float32)).to(tl.bfloat16))
    tl.store(out+(page*2+b)*PAGE*H*D+f,value,f<PAGE*H*D)


class QuantCache:
    dtype=torch.bfloat16

    def __init__(self,*,recent,tile,layers,heads,dim,patches,scale,window,capacity,device,offload_kv):
        self.dy,self.dx=tile
        assert patches==576 and scale==8 and 0<recent<window and dim==triton.next_power_of_2(dim) and not offload_kv
        assert 18%self.dy==0 and 32%self.dx==0
        self.gf=self.dy*self.dx
        self.page=576//self.gf
        self.recent,self.old=recent,window-recent
        self.window,self.capacity=window,capacity
        self.heads,self.dim,self.layers=heads,dim,layers
        self.base=(8+recent)*self.gf
        self.special=self.base+self.old
        sp=math.ceil((capacity+1)*5/self.page)
        self.npages=self.special+sp
        self.pool=torch.empty((layers,self.npages,2,self.page,heads,dim),dtype=self.dtype,device=device)
        self.codes=torch.empty((layers,self.old,2,576-self.page,heads,dim),dtype=torch.int8,device=device)
        self.scales=torch.empty(self.codes.shape[:-1],dtype=self.dtype,device=device)
        self.scratch=torch.empty(((8+window)*self.gf+sp,2,self.page,heads,dim),dtype=self.dtype,device=device)
        self.workspace=torch.empty(64<<20,device=device,dtype=torch.uint8)
        self.wrapper=flashinfer.BatchPrefillWithPagedKVCacheWrapper(self.workspace,kv_layout='NHD',backend='fa2')
        self.device=device
        self.sampled_read=True
        self.count=0
        self.last=None
        self.qptr=torch.tensor([0,581],dtype=torch.int32)

    def frame_page(self,i):
        return (i if i<8 else 8+(i-8)%self.recent)*self.gf

    def begin(self):
        n=self.count
        if n>=self.capacity:
            raise ValueError('keyframe capacity reached')
        dense=not self.sampled_read and n>=8+self.recent
        if self.last==(n,dense):return
        pages=[]
        for i in [*range(min(n+1,8)),*range(max(8,n-self.window+1),n+1)]:
            if 8<=i<=n-self.recent:
                old=(i-8)%self.old
                if dense:
                    pages.extend(-1-old*self.gf-j for j in range(self.gf))
                else:
                    pages.append(self.base+old)
            else:
                start=self.frame_page(i)
                pages.extend(range(start,start+self.gf))
        special=(n+1)*5
        pages.extend(range(self.special,self.special+math.ceil(special/self.page)))
        ids=torch.tensor(pages,dtype=torch.int32)
        self.copy_map=ids.to(self.device) if dense else None
        if dense:ids=torch.arange(len(pages),dtype=torch.int32)
        self.wrapper.plan(self.qptr,torch.tensor([0,len(pages)],dtype=torch.int32),ids,
                          torch.tensor([special%self.page or self.page],dtype=torch.int32),
                          self.heads,self.heads,self.dim,self.page,q_data_type=self.dtype,kv_data_type=self.dtype)
        self.last=(n,dense)

    def _write(self,l,k,v,packed):
        _write_page[(581,triton.cdiv(self.heads*self.dim,256))](
            k,v,self.pool[l],self.frame_page(self.count),-1,self.count*5,*k.stride(),*v.stride(),
            self.special,self.page,self.heads,self.dim,self.dy,self.dx,False,packed,256)

    def write(self,l,k,v):self._write(l,k,v,False)
    def write_packed(self,l,k,v):self._write(l,k[0].transpose(0,1),v[0].transpose(0,1),True)

    def restore(self,l):
        if self.copy_map is None:return self.pool[l]
        n=len(self.copy_map)
        _restore[(n,2,triton.cdiv(self.page*self.heads*self.dim,2048))](
            self.pool[l],self.codes[l],self.scales[l],self.scratch,self.copy_map,
            self.base,self.page,self.dy,self.dx,self.heads,self.dim,2048)
        return self.scratch

    def run(self,l,q):
        return self.wrapper.run(q if q.stride(-1)==1 else q.contiguous(),self.restore(l))

    def commit(self):
        aged=self.count+1-self.recent
        if aged>=8:
            _age[(triton.cdiv(576*self.heads,16),2,self.layers)](
                self.pool,self.codes,self.scales,self.frame_page(aged),(aged-8)%self.old,self.npages,
                self.base,self.old,self.page,self.dy,self.dx,self.heads,self.dim,16)
        self.count+=1

    def rollback(self):pass
