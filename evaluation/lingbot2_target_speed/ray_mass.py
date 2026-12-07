"""Account for the original pixel area represented by each reduced-grid patch, relative to special tokens."""
from functools import partial
import importlib.util
import math
from pathlib import Path
from types import MethodType

import flashinfer
import torch
from torch.nn import functional as F

import fast_region
from grid import SIZES
import ray_aperture


def _kernel_args(dim):
    spec = importlib.util.spec_from_file_location(
        'lingbot_historical_mass', Path(__file__).resolve().parents[1] / 'lingbot2_mass/plugin.py')
    plugin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plugin)
    return plugin.jit_args(dim)


def patch_bias(patches, specials, multiplier, device, *, packed):
    """A packed stream has patches first; an independent frame has its specials first."""
    keys = patches + specials
    # Align row stride for the memory-efficient CUDA SDPA path.
    bias = torch.zeros((1, 1, 1, math.ceil(keys / 8) * 8), device=device, dtype=torch.float32)
    start = patches if packed else 0
    bias[..., start:start + specials] = -math.log(multiplier)
    return bias[..., :keys]


def with_area_weight(cache, multiplier):
    scale = cache.dim ** -.5
    raw_bias = math.log(multiplier) / scale
    cache.wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        cache.workspace, kv_layout='NHD', backend='fa2', jit_args=_kernel_args(cache.dim))

    def run(layer, q):
        if cache.pending is None or layer not in cache.pending['written']:
            raise RuntimeError('Attention needs the current frame in the cache')
        # Stream packs all live patch pages, then all historical specials including
        # evicted patch frames; the special tail can span multiple pages.
        patch_count = len(cache.pending['active']) * cache.patches
        return cache.wrapper.run(q.contiguous(), cache.pool[layer], 0, patch_count, raw_bias, scale)

    cache.run = run
    return cache


def _dino(self, x, rope=None):
    batch, count, channels = x.shape
    qkv = self.qkv(x).reshape(batch, count, 3, self.num_heads, channels // self.num_heads)
    q, k, v = (t.transpose(1, 2) for t in qkv.unbind(2))
    if self.use_qk_norm:
        q, k = self.q_norm(q), self.k_norm(k)
    if rope is not None:
        q, k = self.apply_rope(q, k, rope)
    output = F.scaled_dot_product_attention(q, k, v, attn_mask=self.patch_area_bias)
    return self.proj_drop(self.proj(output.transpose(1, 2).reshape_as(x)))


def _frame(self, x, pos=None):
    q, k, v = self.project(x)
    if self.rope is not None:
        q, k = self.rope(q, pos), self.rope(k, pos)
    output = F.scaled_dot_product_attention(q, k, v, attn_mask=self.patch_area_bias)
    return self.proj_drop(self.proj(output.transpose(1, 2).reshape_as(x)))


def install(model, name):
    mode, width_text = name.rsplit('_', 1)
    width = int(width_text)
    if width not in SIZES or mode not in {
            'global', 'all', 'blendglobal', 'blendall', 'globalunit', 'blendglobalunit'}:
        raise ValueError(name)
    if mode.startswith('blend'):
        ray_aperture.install(model, f'blend_{width}')
    else:
        fast_region.install(model, f'uniform_{width}')
    h, w = SIZES[width]
    patches = (h // 16) * (w // 16)
    native_patches = (model.height // 16) * (model.width // 16)
    multiplier = 1. if mode.endswith('unit') else native_patches / patches
    aggregator = model._native.aggregator
    specials = 5
    prefix = model.config.scale_frames
    prefix_bias = patch_bias(prefix * patches, prefix * specials, multiplier, model.device, packed=True)

    if mode.endswith('all'):
        encoder = aggregator.patch_embed
        if 1 + encoder.n_storage_tokens != specials:
            raise ValueError('The frame and DINO special-token counts differ')
        local_bias = patch_bias(patches, specials, multiplier, model.device, packed=False)
        for blocks, method in ((encoder.blocks, _dino), (aggregator.frame_blocks, _frame)):
            for block in blocks:
                attention = block.attn
                attention.register_buffer('patch_area_bias', local_bias, persistent=False)
                attention.forward = MethodType(method, attention)

    original_cache = model.cache_factory
    model.cache_factory = lambda **kwargs: with_area_weight(original_cache(**kwargs), multiplier)
    original_create = model.create_stream

    def create(self, **kwargs):
        stream = original_create(**kwargs)
        stream.prefix_attention = partial(F.scaled_dot_product_attention, attn_mask=prefix_bias)
        return stream

    model.create_stream = MethodType(create, model)
    model.metadata['ray_mass'] = dict(mode=mode, patches=patches, full_patches=native_patches,
                                      multiplier=multiplier, log_patch_weight=math.log(multiplier))
    return model
