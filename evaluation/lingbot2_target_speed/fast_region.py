"""Identical K/V values with single-launch writes for arbitrary patch counts and optional read-only queries."""
from types import MethodType

import torch
import triton
import triton.language as tl

from grid import Stream
from lingbot_map2.layers.flashinfer_cache import PagedKVCache


@triton.jit(do_not_specialize=['page','tail'])
def _store(K,V,pool,page,tail, K0:tl.constexpr,K1:tl.constexpr,K2:tl.constexpr,
           V0:tl.constexpr,V1:tl.constexpr,V2:tl.constexpr,
           PATCH:tl.constexpr,TOKENS:tl.constexpr,SPECIAL:tl.constexpr,SPECIAL_PAGE:tl.constexpr,
           HEADS:tl.constexpr,DIM:tl.constexpr,PACKED:tl.constexpr,BLOCK:tl.constexpr):
    token=tl.program_id(0)
    feature=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    head,dim=feature//DIM,feature%DIM
    if PACKED:
        source=tl.where(token<PATCH,token,TOKENS-SPECIAL+(token-PATCH))
    else:
        source=tl.where(token<PATCH,token+SPECIAL,token-PATCH)
    valid=feature<HEADS*DIM
    key=tl.load(K+source*K0+head*K1+dim*K2,valid)
    value=tl.load(V+source*V0+head*V1+dim*V2,valid)
    special_index=tail+token-PATCH
    dest_page=tl.where(token<PATCH,page,SPECIAL_PAGE+special_index//PATCH)
    offset=tl.where(token<PATCH,token,special_index%PATCH)
    target=pool+((2*dest_page*PATCH+offset)*HEADS*DIM+feature)
    tl.store(target,key,valid)
    tl.store(target+PATCH*HEADS*DIM,value,valid)


def activate(cache):
    if not isinstance(cache,PagedKVCache) or cache.offload_kv:
        raise ValueError('Packed fast routing requires a single GPU-resident PagedKVCache')
    base_begin=cache.begin
    last_plan=None
    last_active=None
    def begin():
        nonlocal last_plan,last_active
        if cache.pending is not None:
            raise RuntimeError('Nested K/V write transaction')
        page=cache.free[-1]
        key=cache.count,page,getattr(cache,'read_low',False),id(getattr(cache.wrapper.plan,'__func__',cache.wrapper.plan))
        if key==last_plan:
            cache.pending={'page':page,'active':last_active,'written':set()}
        else:
            base_begin()
            last_plan=key
            last_active=cache.pending['active']
    def write(layer,k,v,packed=False):
        if cache.pending is None or layer in cache.pending['written']:
            raise RuntimeError('Invalid K/V write')
        if packed:
            k,v=k[0].transpose(0,1),v[0].transpose(0,1)
        if k.shape!=v.shape or k.shape[0]<cache.patches+cache.special:
            raise ValueError('Insufficient K/V tokens for this cache grid')
        _store[(cache.patches+cache.special,triton.cdiv(cache.heads*cache.dim,256))](
            k,v,cache.pool[layer],cache.pending['page'],cache.count*cache.special,
            *k.stride(),*v.stride(),cache.patches,k.shape[0],cache.special,cache.patch_pages,
            cache.heads,cache.dim,packed,256)
        cache.pending['written'].add(layer)
    cache.begin=begin
    cache.write=write
    cache.write_packed=lambda layer,k,v:write(layer,k,v,True)
    return cache


def install(model,name):
    if name=='native':
        model.local_layers=[]
        model.cache_factory=PagedKVCache
        def create(owner,**kw):
            if owner._stream is not None:
                raise RuntimeError('Active stream')
            owner._stream=Stream(owner,**kw)
            return owner._stream
        model.create_stream=MethodType(create,model)
    elif name.startswith('uniform_'):
        import grid
        grid.install(model,name)
    else:
        import steady_tiles
        steady_tiles.install(model,name)
    original=model.cache_factory
    model.cache_factory=lambda **kw:activate(original(**kw))
    return model
