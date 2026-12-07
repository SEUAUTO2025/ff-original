"""Mixed 512/256 inference with one K/V bank. The coarse grid occupies one of four full-grid subpages."""
import math
from pathlib import Path
import sys

import torch
import triton
import triton.language as tl

import grid
import anchor_grid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lingbot2_fast.cache import FastCache


@triton.jit(do_not_specialize=['current_page', 'special_offset'])
def _write_read_tokens(K, V, pool, current_page, special_offset,
                       SK0: tl.constexpr, SK1: tl.constexpr, SK2: tl.constexpr,
                       SV0: tl.constexpr, SV1: tl.constexpr, SV2: tl.constexpr,
                       SPECIAL_PAGE: tl.constexpr, PAGE: tl.constexpr,
                       HEADS: tl.constexpr, DIM: tl.constexpr,
                       PACKED: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    data = tl.program_id(1)*BLOCK + tl.arange(0, BLOCK)
    h, d = data//DIM, data%DIM
    src = token if PACKED else tl.where(token<PAGE, token+5, token-PAGE)
    k = tl.load(K + src*SK0 + h*SK1 + d*SK2, data<HEADS*DIM, other=0)
    v = tl.load(V + src*SV0 + h*SV1 + d*SV2, data<HEADS*DIM, other=0)
    tail = special_offset + token - PAGE
    page = tl.where(token<PAGE, current_page, SPECIAL_PAGE+tail//PAGE)
    row = tl.where(token<PAGE, token, tail%PAGE)
    ptr = pool + (2*page*PAGE+row)*HEADS*DIM + data
    tl.store(ptr, k, data<HEADS*DIM)
    tl.store(ptr+PAGE*HEADS*DIM, v, data<HEADS*DIM)


class SharedCache(FastCache):
    def __init__(self, **kwargs):
        super().__init__(recent=1, tile=(2,2), reorder=True, **kwargs)
        self.read_low = False
        self.low_query_ptr = torch.tensor([0,self.page+5], dtype=torch.int32)

    def begin(self):
        n = self.count
        if n >= self.capacity:
            raise ValueError('keyframe capacity reached')
        if self.last_plan == (n, self.read_low):
            return
        pages = []
        for i in [*range(min(8,n+1)), *range(max(8,n-self.window+1),n+1)]:
            base = self.slot(i)*4
            # Grid representatives at 512 -> 256 are (odd row, odd column).
            pages.extend([base+3] if self.read_low else range(base,base+4))
        special_tokens = (n+1)*5
        pages.extend(range(self.special_start, self.special_start+math.ceil(special_tokens/self.page)))
        def ptr(values):
            return torch.tensor(values,dtype=torch.int32)
        self.wrapper.plan(self.low_query_ptr if self.read_low else self.q_indptr,
                          ptr([0,len(pages)]),ptr(pages),ptr([special_tokens%self.page or self.page]),
                          self.heads,self.heads,self.dim,self.page,q_data_type=self.dtype,kv_data_type=self.dtype)
        self.last_plan = n, self.read_low

    def _write(self, layer, k, v, packed):
        if not self.read_low:
            return super()._write(layer, k, v, packed)
        _write_read_tokens[(self.page+5,triton.cdiv(self.heads*self.dim,256))](
            k,v,self.pool[layer],self.slot(self.count)*4+3,self.count*5,
            *k.stride(),*v.stride(),self.special_start,self.page,self.heads,self.dim,packed,256)

    def commit(self):
        if self.read_low:
            raise RuntimeError('A read-only frame cannot commit')
        super().commit()


def install(model, name):
    mode, width = name.split('_')
    if width != '256' or mode not in ('bracket','mixed','residual','fullenc'):
        raise ValueError(name)
    (anchor_grid if mode in ('residual','fullenc') else grid).install(model, name)
    model.cache_factory = SharedCache
    model.metadata['shared_grid'] = '4 interleaved subpages, single-copy K/V; low queries select phase (1,1)'
    return model
