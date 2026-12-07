"""Two numerically equivalent weighted-attention plans using fused KV writes."""
import math
from pathlib import Path
import sys

import flashinfer
import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'evaluation/lingbot2_fast'))
from cache import FastCache


@triton.jit
def _combine(native, native_lse, old, old_lse, output,
             D: tl.constexpr, N: tl.constexpr, MASS_LOG2: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0,BLOCK)
    j = i//D
    a = tl.load(native_lse+j,i<N,other=0.)
    b = tl.load(old_lse+j,i<N,other=0.) + MASS_LOG2
    m = tl.maximum(a,b)
    wa = tl.exp2(a-m)
    wb = tl.exp2(b-m)
    x = tl.load(native+i,i<N,other=0.).to(tl.float32)
    y = tl.load(old+i,i<N,other=0.).to(tl.float32)
    tl.store(output+i,(wa*x+wb*y)/(wa+wb),i<N)


class SplitCache(FastCache):
    def __init__(self,multiplier,tile,**kwargs):
        super().__init__(recent=16,tile=tile,reorder=False,**kwargs)
        self.old_wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            torch.empty_like(self.workspace),kv_layout='NHD',backend='fa2')
        self.logmass = math.log2(multiplier)
        shape=(581,self.heads,self.dim)
        def buf(shape,dtype):return torch.empty(shape,device=self.pool.device,dtype=dtype)
        self.out_native,self.out_old = (buf(shape,self.dtype) for _ in range(2))
        self.lse_native,self.lse_old = (buf(shape[:-1],torch.float32) for _ in range(2))

    def _plan_pages(self,wrapper,ids,last):
        def ix(xs):return torch.tensor(xs,dtype=torch.int32)
        wrapper.plan(self.q_indptr,ix([0,len(ids)]),ix(ids),ix([last]),self.heads,self.heads,
                     self.dim,self.page,q_data_type=self.dtype,kv_data_type=self.dtype)

    def begin(self):
        n=self.count
        if n>=self.capacity:raise ValueError('keyframe capacity reached')
        if self.last_plan==n:return
        native,old=[],[]
        for i in [*range(min(n+1,8)),*range(max(8,n-self.window+1),n+1)]:
            slot=self.slot(i)
            if 8<=i<=n-self.recent:
                old.append(self.sample_start+slot-8)
            else:
                start=slot*self.pages_per_frame
                native.extend(range(start,start+self.pages_per_frame))
        sp=(n+1)*5
        native.extend(range(self.special_start,self.special_start+math.ceil(sp/self.page)))
        self._plan_pages(self.wrapper,native,sp%self.page or self.page)
        self.has_old=bool(old)
        if self.has_old:self._plan_pages(self.old_wrapper,old,self.page)
        self.last_plan=n

    def run(self,layer,q):
        q=q if q.stride(-1)==1 else q.contiguous()
        if not self.has_old:return self.wrapper.run(q,self.pool[layer])
        self.wrapper.run(q,self.pool[layer],out=self.out_native,lse=self.lse_native,return_lse=True)
        self.old_wrapper.run(q,self.pool[layer],out=self.out_old,lse=self.lse_old,return_lse=True)
        out=torch.empty_like(self.out_native)
        n=out.numel()
        _combine[(triton.cdiv(n,256),)](self.out_native,self.lse_native,self.out_old,
                                          self.lse_old,out,self.dim,n,self.logmass,256)
        return out


def optimized_jit_args(dim, make_args):
    args=make_args(dim)
    args[0]=f'lingbot_historical_mass_fast_v2_d{dim}'
    source=args[-1]
    source=source.replace('float sm_scale_log2;', 'float sm_scale_log2, offset; uint32_t start, length;')
    source=source.replace('qo_len = p.get_qo_len', '''offset = static_cast<float>(p.raw_bias);
    start = static_cast<uint32_t>(p.aged_start);
    length = static_cast<uint32_t>(p.aged_end - p.aged_start);
    qo_len = p.get_qo_len''')
    source=source.replace('((kv_idx >= params.aged_start && kv_idx < params.aged_end) ? params.raw_bias : 0.f)',
                          '(kv_idx - start < length ? offset : 0.f)')
    args[-1]=source
    return args


class FusedMassCache(FastCache):
    def __init__(self,multiplier,tile,*,make_args,**kwargs):
        super().__init__(recent=16,tile=tile,reorder=False,**kwargs)
        self.sm_scale=self.dim**-.5
        self.raw_bias=math.log(multiplier)/self.sm_scale
        self.first_aged=8*576
        self.wrapper=flashinfer.BatchPrefillWithPagedKVCacheWrapper(self.workspace,kv_layout='NHD',
                                backend='fa2',jit_args=optimized_jit_args(self.dim,make_args))

    def begin(self):
        super().begin()
        aged=max(0,min(self.window-self.recent,self.count-self.recent-7))
        self.last_aged=self.first_aged+aged*self.page

    def run(self,layer,q):
        return self.wrapper.run(q if q.stride(-1)==1 else q.contiguous(),self.pool[layer],
                                self.first_aged,self.last_aged,self.raw_bias,self.sm_scale)
