"""Use one patch per 2x2 cell of older pages only on transient frames."""
import math
from types import MethodType

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['source_page', 'dest_slot'])
def _sample_pages(addresses, source_page, dest_slot, FULL_PAGES: tl.constexpr,
                  FEATURES: tl.constexpr, BLOCK: tl.constexpr, indices=None):
    layer = tl.program_id(0)
    pool = tl.load(addresses + layer).to(tl.pointer_type(tl.bfloat16))
    off = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    cell = off // FEATURES
    feature = off % FEATURES
    mask = off < 144 * FEATURES
    if indices is None:
        patch = (cell // 16) * 64 + (cell % 16) * 2
    else:
        patch = tl.load(indices + cell, mask, other=0)
    source = (2 * source_page * 576 + patch) * FEATURES + feature
    dst = ((2 * (FULL_PAGES + dest_slot // 4) * 576 + (dest_slot % 4) * 144)
           * FEATURES + off)
    tl.store(pool + dst, tl.load(pool + source, mask), mask)
    tl.store(pool + dst + 576 * FEATURES, tl.load(pool + source + 576 * FEATURES, mask), mask)


def _pages(active, count, recent, scale, patch_pages, full_pages, special):
    """Offsets into K and V virtual pages of 144 tokens; V base trails K by 576."""
    result = []
    for index, page in active:
        if scale <= index <= count - recent:
            slot = page - scale
            if slot < 0:
                raise RuntimeError('A post-prefix frame occupies a prefix page')
            result.append(8 * (full_pages + slot // 4) + slot % 4)
        else:
            result.extend(range(8 * page, 8 * page + 4))
    tokens = (count + 1) * special
    for chunk in range(math.ceil(tokens / 144)):
        result.append(8 * (patch_pages + chunk // 4) + chunk % 4)
    return result, (tokens - 1) % 144 + 1


def _attach_pool(pool, recent, stats, representatives=None):
    import flashinfer
    if (pool.patches, pool.special, pool.scale, pool.layers, pool.dtype) != (576, 5, 8, 24, torch.bfloat16):
        raise ValueError('Expected the native 512x288 checkpoint, 24 layers and bf16 pages')
    if pool.offload_kv or pool.count != 0 or not 0 < recent < pool.window:
        raise ValueError('Attach at creation to a GPU-resident canonical cache')
    full_pages = pool.patch_pages + pool.special_pages
    extra_pages = math.ceil((pool.patch_pages - pool.scale) / 4)
    views = []
    addresses = []
    for layer in range(pool.layers):
        # The canonical view has the original shape, strides and ordering. It is still
        # empty when the factory runs. Extra storage contains post-prefix samples only.
        shape = pool.pool[layer].shape
        storage = pool.pool[layer].new_empty((full_pages + extra_pages, *shape[1:]))
        pool.pool[layer] = storage[:full_pages]
        small = storage.view(-1, 144, pool.heads, pool.dim)
        views.append((small[:-4], small[4:]))
        addresses.append(storage.data_ptr())
    addresses = torch.tensor(addresses, dtype=torch.int64, device=pool.device)
    reader = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        pool.workspace, kv_layout='NHD', backend='fa2')
    original_begin, original_run, original_commit = pool.begin, pool.run, pool.commit
    last_plan = None
    last_active = None
    sparse = False
    pool.use_short_history = False
    stats['extra_kv_bytes'] = extra_pages * 2 * 576 * pool.heads * pool.dim * 2 * pool.layers

    def begin():
        nonlocal sparse, last_plan, last_active
        sparse = pool.use_short_history and pool.count >= pool.scale + recent
        if not sparse:
            original_begin()
            return
        if pool.pending is not None or pool.count >= pool.capacity:
            raise RuntimeError('Invalid transient cache transaction')
        page = pool.free[-1]
        key = (pool.count, page)
        if key != last_plan:
            active = [(i, p) for i, p in pool.active
                      if i < pool.scale or i >= max(pool.scale, pool.count + 1 - pool.window)]
            last_active = active + [(pool.count, page)]
            ids, last_len = _pages(last_active, pool.count, recent, pool.scale,
                                   pool.patch_pages, full_pages, pool.special)
            ptr = [torch.tensor(v, dtype=torch.int32)
                   for v in ([0, pool.patches + pool.special], [0, len(ids)], ids, [last_len])]
            reader.plan(*ptr, pool.heads, pool.heads, pool.dim, 144,
                        q_data_type=pool.dtype, kv_data_type=pool.dtype)
            last_plan = key
        pool.pending = {'page': page, 'active': last_active, 'written': set()}
        stats['compressed_frames'] += 1

    def run(layer, q):
        if not sparse:
            return original_run(layer, q)
        if layer not in pool.pending['written'] or q.dtype != pool.dtype:
            raise ValueError('Invalid transient layer read')
        return reader.run(q.contiguous(), views[layer])

    def commit():
        if pool.count >= pool.scale:
            if pool.pending is None or len(pool.pending['written']) != pool.layers or sparse:
                raise RuntimeError('Only complete full-history updates may commit')
            page = pool.pending['page']
            slot = page - pool.scale
            if slot < 0:
                raise RuntimeError('Prefix page was reused')
            features = pool.heads * pool.dim
            extra_args = () if representatives is None else (representatives(),)
            _sample_pages[(pool.layers, triton.cdiv(144 * features, 256))](
                addresses, page, slot, full_pages, features, 256, *extra_args)
        original_commit()

    pool.begin, pool.run, pool.commit = begin, run, commit
    return pool


def attach(model, recent=16, representatives=None, first_raw_id=0):
    """Optionally supply a GPU int32 row of 144 patch IDs per committed raw frame."""
    factory, create = model.cache_factory, model.create_stream

    def make_pool(**kwargs):
        stream = model._stream
        pick = None if representatives is None else lambda: representatives(stream.history_arrival)
        return _attach_pool(factory(**kwargs), recent, stream.tracking_stats['ordinary_cache'], pick)

    def make_stream(owner, **kwargs):
        stream = create(**kwargs)
        stats = {'recent': recent, 'cell': [2, 2], 'compressed_frames': 0, 'transient_frames': 0}
        stream.tracking_stats = {**getattr(stream, 'tracking_stats', {}), 'ordinary_cache': stats}
        online = stream.online
        if representatives is not None:
            stream.history_arrival = first_raw_id
            stats['applied_raw_ids'] = []

        def routed(frame, *, persistent=True):
            if stream._paged is not None:
                stream._paged.use_short_history = not persistent
            if not persistent:
                stats['transient_frames'] += 1
            if representatives is not None:
                before = stats['compressed_frames']
                result = online(frame, persistent=persistent)
                if stats['compressed_frames'] > before:
                    stats['applied_raw_ids'].append(stream.history_arrival)
                stream.history_arrival += 1
                return result
            return online(frame, persistent=persistent)

        stream.online = routed
        return stream

    model.cache_factory = make_pool
    model.create_stream = MethodType(make_stream, model)
    return model
