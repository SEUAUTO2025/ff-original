"""Transactional spatial cache with fused K/V storage and reusable FlashInfer plans."""
import math

import flashinfer
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['frame_page', 'sample_page', 'special_token'])
def _write_page(K, V, pool, frame_page, sample_page, special_token,
                SK0: tl.constexpr, SK1: tl.constexpr, SK2: tl.constexpr,
                SV0: tl.constexpr, SV1: tl.constexpr, SV2: tl.constexpr,
                SPECIAL_START: tl.constexpr, PAGE: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                DY: tl.constexpr, DX: tl.constexpr, REORDER: tl.constexpr, PACKED_IN: tl.constexpr,
                BLOCK: tl.constexpr):
    token = tl.program_id(0)
    features = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    head, channel = features // D, features % D
    if PACKED_IN:
        src = token
    else:
        src = tl.where(token < 576, token + 5, token - 576)
    k = tl.load(K + src*SK0 + head*SK1 + channel*SK2, features < H*D)
    v = tl.load(V + src*SV0 + head*SV1 + channel*SV2, features < H*D)
    y, x = token // 32, token % 32
    subpage = (y % DY)*DX + x % DX
    subtoken = (y // DY)*(32 // DX) + x // DX
    if REORDER:
        patch_page = frame_page + subpage
        patch_token = subtoken
    else:
        patch_page = frame_page + token // PAGE
        patch_token = token % PAGE
    pos = special_token + token - 576
    page = tl.where(token < 576, patch_page, SPECIAL_START + pos // PAGE)
    off = tl.where(token < 576, patch_token, pos % PAGE)
    ptr = pool + (2 * page * PAGE + off)*H*D + features
    tl.store(ptr, k, features < H*D)
    tl.store(ptr + PAGE*H*D, v, features < H*D)
    if not REORDER:
        # Each physical dense frame has one independent representative page.
        # Temporary writes touch only the current slot's reserved sidecar.
        if token < 576 and subpage == 0:
            side = pool + (2*sample_page*PAGE + subtoken)*H*D + features
            # Prefix frames never use representative pages.
            tl.store(side,k,(features < H*D) & (sample_page >= 0))
            tl.store(side+PAGE*H*D,v,(features < H*D) & (sample_page >= 0))


class FastCache:
    dtype = torch.bfloat16

    def __init__(self, *, recent, tile, reorder, layers, heads, dim, patches, scale, window, capacity,
                 device, offload_kv):
        self.dy, self.dx = tile
        assert patches == 576 and scale == 8 and 0 < recent < window and not offload_kv
        assert 18 % self.dy == 0 and 32 % self.dx == 0
        self.reorder, self.recent, self.window = reorder, recent, window
        self.pages_per_frame = self.dy * self.dx
        self.page = patches // self.pages_per_frame
        self.heads, self.dim, self.capacity = heads, dim, capacity
        self.sample_start = (8+window)*self.pages_per_frame
        self.special_start = self.sample_start + (0 if reorder else window)
        pages = self.special_start + math.ceil((capacity+1)*5/self.page)
        self.pool = torch.empty((layers,pages,2,self.page,heads,dim), device=device,dtype=self.dtype)
        self.workspace = torch.empty(64 << 20, device=device,dtype=torch.uint8)
        self.wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(self.workspace, kv_layout='NHD', backend='fa2')
        self.sampled_read = True
        self.count = 0
        self.last_plan = None
        self.q_indptr = torch.tensor([0,581],dtype=torch.int32)

    def slot(self, i):
        return i if i < 8 else 8 + (i-8) % self.window

    def begin(self):
        n = self.count
        if n >= self.capacity:
            raise ValueError('keyframe capacity reached')
        sparse = self.sampled_read and n >= 8+self.recent
        if self.last_plan == (n, sparse):
            return
        ids = []
        for i in [*range(min(8,n+1)), *range(max(8,n-self.window+1),n+1)]:
            slot = self.slot(i)
            start = slot*self.pages_per_frame
            if sparse and 8<=i<=n-self.recent:
                ids.append(start if self.reorder else self.sample_start + slot-8)
            else:
                ids.extend(range(start,start+self.pages_per_frame))
        specials = (n+1)*5
        ids.extend(range(self.special_start,self.special_start+math.ceil(specials/self.page)))
        def indices(x):
            return torch.tensor(x,dtype=torch.int32)
        self.wrapper.plan(self.q_indptr,indices([0,len(ids)]),indices(ids),indices([specials%self.page or self.page]),
                          self.heads,self.heads,self.dim,self.page,q_data_type=self.dtype,kv_data_type=self.dtype)
        self.last_plan = n, sparse

    def _write(self, layer, k, v, packed):
        slot = self.slot(self.count)
        _write_page[(581,triton.cdiv(self.heads*self.dim,256))](
            k, v, self.pool[layer], slot*self.pages_per_frame,
            self.sample_start + slot-8 if self.count>=8 else -1,
            self.count*5, *k.stride(), *v.stride(), self.special_start,self.page,self.heads,self.dim,
            self.dy,self.dx,self.reorder,packed,256)

    def write(self, layer, k, v):
        self._write(layer, k, v, False)

    def write_packed(self, layer, k, v):
        self._write(layer, k[0].transpose(0,1), v[0].transpose(0,1), True)

    def run(self, layer, q):
        # FlashInfer FA2 accepts separate query token/head strides.
        # A contiguous head dimension is sufficient for its vectorized loads.
        return self.wrapper.run(q if q.stride(-1) == 1 else q.contiguous(), self.pool[layer])

    def commit(self):
        self.count += 1

    def rollback(self):
        pass
