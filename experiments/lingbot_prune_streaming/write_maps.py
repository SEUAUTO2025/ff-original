"""Repair only newly published values of surviving layers in a pruned stream."""
from contextlib import contextmanager
from pathlib import Path
import re
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/lingbot_prune_streaming/write_v'
sys.path.insert(0, str(ROOT / 'acc-research/experiments/lingbot2_training_free'))
from campaign_stream import PrunedStream
from lingbot_map2.layers.flashinfer_cache import PagedKVCache

STAGES = (11, 15, 17, 23)
BUDGET_SKIP = {12: set(range(5, 11)), 16: set(range(5, 11)) | {13, 14}}


def special_slices(cache):
    """Locations of this one frame in the packed special-token bank."""
    offset = cache.count * cache.special
    left = cache.special
    while left:
        page, column = divmod(offset, cache.patches)
        take = min(left, cache.patches - column)
        yield page, slice(column, column + take)
        left -= take
        offset += take


def correct(values, fit):
    # [tokens,heads,dim]; each head has its own centered affine map.
    with torch.autocast(device_type=values.device.type, enabled=False):
        x = values.float().transpose(0, 1)
        residual = torch.bmm(x - fit['center'][:, None, :], fit['delta']) + fit['bias'][:, None, :]
        return (x + residual).transpose(0, 1).to(values.dtype)


class CacheHook:
    def __init__(self, cache, indices, mode, maps=None, observer=None):
        if cache.offload_kv:
            raise ValueError('write-V experiments support resident native pages only')
        self.cache = cache
        self.indices = indices
        self.mode = mode
        self.maps = maps
        self.observer = observer
        self.shadow = {}
        if mode == 'read_v':
            self.shadow = {stage: torch.empty_like(cache.pool[index][cache.patch_pages:, 1])
                           for stage, index in indices.items()}
        self.native_commit = cache.commit
        cache.commit = self.publish

    def publish(self):
        cache = self.cache
        if cache.pending is None or len(cache.pending['written']) != cache.layers:
            return self.native_commit()
        page = cache.pending['page']
        # The stream has already run current-frame attention and its output heads.
        if self.observer is not None:
            self.observer(cache, self.indices)
        if self.mode == 'patch_v':
            for stage, index in self.indices.items():
                values = cache.pool[index][page, 1]
                values.copy_(correct(values, self.maps['patch'][stage]))
        elif self.mode in ('memory_v', 'read_v'):
            locations = list(special_slices(cache))
            for stage, index in self.indices.items():
                tail = cache.pool[index][cache.patch_pages:, 1]
                dest = tail if self.mode == 'memory_v' else self.shadow[stage]
                for p, sl in locations:
                    dest[p, sl].copy_(correct(tail[p, sl], self.maps['special'][stage]))
        self.native_commit()

    @contextmanager
    def ordinary_view(self):
        """Expose an alternate special V tail only during one ordinary-frame read.

        Undo even a partially installed view or an exception from a prediction head.
        Ordinary-frame current slots and all past K/patch V slots stay untouched.
        """
        cache = self.cache
        pages, last = divmod(cache.count * cache.special, cache.patches)
        saved = []
        try:
            for stage, shadow in self.shadow.items():
                tail = cache.pool[self.indices[stage]][cache.patch_pages:, 1]
                pairs = []
                if pages:
                    pairs.append((tail[:pages], shadow[:pages]))
                if last:
                    pairs.append((tail[pages, :last], shadow[pages, :last]))
                for target, source in pairs:
                    saved.append((target, target.clone()))
                    target.copy_(source)
            yield
        finally:
            for target, prior in reversed(saved):
                target.copy_(prior)


class ValueStream(PrunedStream):
    def __init__(self, model, mode, *, weights=None, observer=None, **kwargs):
        super().__init__(model, **kwargs)
        self.mode = mode
        self.weights = weights
        self.observer = observer
        self.hook = None
        self.indices = {stage:self.cache_index[stage] for stage in STAGES}
        self.native_factory = getattr(model, 'cache_factory', PagedKVCache)

    def _pool(self, **kwargs):
        cache = self.native_factory(**kwargs)
        self.hook = CacheHook(cache, self.indices, self.mode, self.weights, self.observer)
        return cache

    def online(self, frame, *, persistent=True):
        if self._paged is None:
            # Cache construction happens inside native prefix finalization. Do not
            # leave a new cache factory attached to the model on any return path.
            owner = self.model
            had_factory = 'cache_factory' in vars(owner)
            previous = getattr(owner, 'cache_factory', None)
            owner.cache_factory = self._pool
            try:
                return super().online(frame, persistent=persistent)
            finally:
                if had_factory:
                    owner.cache_factory = previous
                else:
                    delattr(owner, 'cache_factory')
        if not persistent and self.mode == 'read_v':
            with self.hook.ordinary_view():
                return super().online(frame, persistent=False)
        return super().online(frame, persistent=persistent)

    def close(self):
        super().close()
        self.hook = None
        self.observer = None
        self.weights = None


def make_stream(model, variant, output_device='cuda', *, weight_path=None):
    match = re.fullmatch(r'(memory_v|read_v|patch_v)(12|16)', variant)
    if match is None:
        raise ValueError(f'unknown value-correction arm {variant}')
    mode, budget_text = match.groups()
    budget = int(budget_text)
    if set(model.pruning_skip) != BUDGET_SKIP[budget]:
        raise ValueError('write-V weights and current pruning layout differ')
    path = Path(weight_path) if weight_path else OUT / f'b{budget}_maps.pt'
    weights = torch.load(path, map_location='cpu', weights_only=True)
    if weights['budget'] != budget or tuple(weights['stages']) != STAGES:
        raise ValueError(f'incompatible surviving layers in {path}')
    from quality_config import OLD, CUTS, fingerprint
    if weights['base'] != [fingerprint(OLD / 'maps' / f'{a:02}_{b:02}_shared.pt') for a,b in CUTS[budget]]:
        raise ValueError(f'base map mismatch in {path}')
    region = 'patch' if mode == 'patch_v' else 'special'
    maps = {region:{stage:{k:v.to(model.device) for k,v in fit.items()}
                    for stage,fit in weights['maps'][region].items()}}
    return ValueStream(model, mode, weights=maps, output_device=output_device)
