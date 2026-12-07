"""Role- and query-specific history reads using the original streaming heads."""
from functools import partial
from pathlib import Path
import sys
from types import MethodType

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'acc-research/experiments/lingbot2_history'))
from caches import SpatialCache
from stream import Stream

# Descending full-vs-short attention-output sensitivity on independent
# Waymo / ARKitScenes / TartanAir calibration, sorted for layer dispatch.
SENSITIVE = (1, 6, 7, 8)
CANDIDATES = ('sparse', 'commit_top4', 'always_top4', 'special_top4', 'special_all')


def index_plan(cache, *, full):
    count = cache.count
    pages = []
    for i in [*range(min(count + 1, 8)), *range(max(8, count - cache.window + 1), count + 1)]:
        if not full and i >= 8 and i <= count - cache.recent:
            pages.append(cache.reduced_slot(i))
        else:
            slot = cache.full_slot(i)
            pages.extend(range(slot, slot + cache.full_pages))
    special_count = (count + 1) * 5
    special_pages = (special_count + cache.page_size - 1) // cache.page_size
    pages.extend(range(cache.special_start, cache.special_start + special_pages))
    return pages, special_count % cache.page_size or cache.page_size


class PlannedCache(SpatialCache):
    def __init__(self, policy, **kwargs):
        super().__init__('sample', retain_full_history=policy != 'sparse', **kwargs)
        self.policy = policy
        self.persistent = True
        self.plan_key = None

    def begin(self):
        n = self.count
        mode = 'sparse'
        if n >= 8 + self.recent and self.policy != 'sparse':
            if self.policy == 'always_top4' or self.policy == 'commit_top4' and self.persistent:
                mode = 'dense'
            elif self.policy.startswith('special_'):
                mode = 'split'
        key = (n, mode)
        if self.plan_key == key:
            return
        first, last = index_plan(self, full=mode == 'dense')
        q_ptr, kv_ptr, pages, tail = [0, 581], [0, len(first)], first, [last]
        if mode == 'split':
            # Native pack_tokens: all 576 patches precede camera+4 registers.
            second, last = index_plan(self, full=True)
            q_ptr, kv_ptr = [0, 576, 581], [0, len(first), len(first) + len(second)]
            pages, tail = first + second, [last, last]
        args = [torch.tensor(v, device=self.device, dtype=torch.int32) for v in (q_ptr, kv_ptr, pages, tail)]
        self.wrapper.plan(*args, self.heads, self.heads, self.dim, self.page_size,
                          q_data_type=self.dtype, kv_data_type=self.dtype)
        self.plan_key = key


class LayerCache:
    dtype = torch.bfloat16

    def __init__(self, name, **kwargs):
        layers = kwargs.pop('layers')
        assert layers == 24
        if name == 'sparse':
            protected = ()
        elif name == 'special_all':
            protected = tuple(range(layers))
        else:
            protected = SENSITIVE
        self.routes = [None] * layers
        self.caches = []
        for policy, group in [(name, protected), ('sparse', [i for i in range(layers) if i not in protected])]:
            if group:
                cache = PlannedCache(policy, layers=len(group), **kwargs)
                self.caches.append(cache)
                for slot, layer in enumerate(group):
                    self.routes[layer] = (cache, slot)

    def begin(self):
        for cache in self.caches:
            cache.begin()

    def commit(self):
        for cache in self.caches:
            cache.commit()

    def rollback(self):
        for cache in self.caches:
            cache.rollback()

    def write(self, layer, k, v):
        cache, slot = self.routes[layer]
        cache.write(slot, k, v)

    def run(self, layer, q):
        cache, slot = self.routes[layer]
        return cache.run(slot, q)


class RoutedStream(Stream):
    def online(self, frame, *, persistent=True):
        if self._paged is not None:
            for cache in self._paged.caches:
                cache.persistent = persistent
        return super().online(frame, persistent=persistent)


def install(model, name):
    if name not in CANDIDATES:
        raise ValueError(name)
    model.local_layers = []
    model.cache_factory = partial(LayerCache, name)

    def create_stream(self, **kwargs):
        if self._stream is not None:
            raise RuntimeError('Close active stream')
        self._stream = RoutedStream(self, **kwargs)
        return self._stream

    model.create_stream = MethodType(create_stream, model)
    model.metadata['selective_history'] = dict(policy=name, protected_layers=list(SENSITIVE) if 'top4' in name else None,
                                               recent=16, tile=[2, 2], anchor_frames=8, window=64)
    return model
