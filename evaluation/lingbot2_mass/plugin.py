"""A single paged-attention invocation with an additive log inclusion weight."""
from functools import partial
import math
from pathlib import Path
import sys
from types import MethodType

import flashinfer
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'acc-research/experiments/lingbot2_history'))
from caches import SpatialCache
from stream import Stream


# FA2 applies sm_scale_log2 after LogitsTransform on pre-RoPE-corrected raw dot
# products (the incoming q and k already carry RoPE). Float accumulation only.
VARIANT = r'''
struct HistoricalMass : AttentionVariantBase {
  uint32_t qo_len, kv_len, window_left;
  float sm_scale_log2;
  template <typename Params>
  __device__ __host__ HistoricalMass(const Params& p, uint32_t batch_idx, uint8_t*) {
    qo_len = p.get_qo_len(batch_idx);
    kv_len = p.get_kv_len(batch_idx);
    window_left = kv_len;
    sm_scale_log2 = p.sm_scale * math::log2e;
  }
  REGISTER_LOGITS_TRANSFORM(params, logits, batch_idx, qo_idx, kv_idx, qo_head_idx, kv_head_idx, {
    return logits + ((kv_idx >= params.aged_start && kv_idx < params.aged_end) ? params.raw_bias : 0.f);
  })
};
'''


def jit_args(dim):
    return [f'lingbot_historical_mass_v1_d{dim}', torch.bfloat16, torch.bfloat16,
            torch.bfloat16, torch.int32, dim, dim, [], [],
            ['aged_start', 'aged_end', 'raw_bias', 'sm_scale'],
            ['int64_t','int64_t','double','double'], 'HistoricalMass', VARIANT]


class MassCache(SpatialCache):
    def __init__(self, multiplier, tile, **kwargs):
        super().__init__('sample', recent=16, tile=tile, **kwargs)
        self.sm_scale = self.dim ** -0.5
        self.raw_bias = math.log(multiplier)/self.sm_scale
        self.first_aged = 8*576
        self.wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            self.workspace, kv_layout='NHD', backend='fa2', jit_args=jit_args(self.dim))

    def begin(self):
        super().begin()
        aged_frames = max(0, min(self.window-self.recent, self.count-self.recent-8+1))
        self.last_aged = self.first_aged + aged_frames*self.page_size

    def run(self, layer, q):
        return self.wrapper.run(q.contiguous(), self.pool[layer], self.first_aged,
                                self.last_aged, self.raw_bias, self.sm_scale)


# mass2 and mass4 differ only in the logit correction, mass8 increases the tile
# to 2x4 and compensates the full 8:1 historical patch sampling ratio.
SETTINGS = {'mass1': (1., (2,2)), 'mass2': (2., (2,2)), 'mass4': (4., (2,2)),
            'mass4_fast': (4., (2,2)), 'mass4_split': (4., (2,2)), 'mass8': (8., (2,4)), 'mass1_2x4': (1., (2,4)), 'mass4_2x4': (4., (2,4))}


def install(model, variant):
    multiplier, tile = SETTINGS[variant]
    model.local_layers = []
    if variant in {'mass4_fast', 'mass4_split'}:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from optimized import FusedMassCache, SplitCache
        model.cache_factory = (partial(FusedMassCache,multiplier,tile,make_args=jit_args)
                               if variant=='mass4_fast' else partial(SplitCache,multiplier,tile))
    else:
        model.cache_factory = partial(MassCache, multiplier, tile)
    def create_stream(self, **kwargs):
        if self._stream is not None:
            raise RuntimeError('Close active stream')
        self._stream = Stream(self, **kwargs)
        return self._stream
    model.create_stream = MethodType(create_stream, model)
    model.metadata['historical_mass'] = dict(multiplier=multiplier, tile=list(tile), recent=16)
    return model
