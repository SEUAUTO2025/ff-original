"""Transfer the latest keyframe's measured cross-resolution encoder residual to current patches."""
from functools import partial
from types import MethodType

import torch
from torch.nn import functional as F

from grid import GridStream, PairedGridCache, SIZES


def pool_features(tokens, source_grid, target_grid):
    h, w = source_grid
    images = tokens.float().transpose(1, 2).reshape(len(tokens), -1, h, w)
    pooled = F.interpolate(images, target_grid, mode='bilinear', align_corners=False, antialias=True)
    return pooled.flatten(2).transpose(1, 2)


class FeatureTransport:
    def __init__(self, grid, device, radius=4):
        y, x = torch.meshgrid(torch.arange(grid[0], device=device),
                              torch.arange(grid[1], device=device), indexing='ij')
        self.coords = torch.stack((y.flatten(), x.flatten()), dim=1)
        self.near = (self.coords[:, None] - self.coords[None, :]).abs().amax(-1) <= radius
        self.keys = self.delta = None

    def fit(self, coarse, fine_pooled):
        coarse = coarse.float()
        self.keys = F.normalize(coarse, dim=-1)
        # Preserve feature magnitude at the aggregator input after spatial averaging.
        self.delta = F.normalize(fine_pooled.float(), dim=-1) * coarse.norm(dim=-1, keepdim=True) - coarse

    def apply(self, tokens):
        cosine = F.normalize(tokens.float(), dim=-1) @ self.keys.T
        cosine = cosine.masked_fill(~self.near, -2.)
        quality, match = cosine.max(dim=1)
        reverse = cosine.argmax(dim=0)[match]
        cycle_error = (self.coords[reverse] - self.coords).abs().amax(dim=1)
        # Unseen content and unstable correspondences keep their current encoder features.
        gate = ((quality - .55) / .35).clamp(0, 1) * (cycle_error <= 1)
        return (tokens.float() + gate[:, None] * self.delta[match]).to(tokens.dtype)


class AnchorGridStream(GridStream):
    def __init__(self, model, *, mode, **kwargs):
        super().__init__(model, **kwargs)
        self.mode = mode
        self.agg = model._native.aggregator
        self.big = tuple(n // 16 for n in self.high_hw)
        self.small = tuple(n // 16 for n in self.low_hw)
        self.transport = FeatureTransport(self.small, model.device) if mode == 'residual' else None
        self.key_image = self.key_features = self.read_image = None
        self.is_read = self.paired = False
        self.pre_hook = self.agg.patch_embed.register_forward_pre_hook(self._encoder_input)
        self.post_hook = self.agg.patch_embed.register_forward_hook(self._encoder_output)

    def _encoder_input(self, _encoder, inputs):
        pixels = inputs[0]
        if not self.is_read:
            if self.mode == 'residual':
                self.key_image = F.interpolate(pixels[-1:], size=self.low_hw, mode='bilinear',
                                               align_corners=False, antialias=True)
            return None
        if self.mode == 'fullenc':
            return (self.read_image,)
        # Encode the last full anchor at low resolution only if it was followed by a read.
        self.paired = self.key_image is not None
        return (torch.cat((self.key_image, pixels), dim=0),) if self.paired else None

    def _encoder_output(self, _encoder, _inputs, output):
        tokens = output['x_norm_patchtokens']
        if not self.is_read:
            if self.mode == 'residual':
                self.key_features = pool_features(tokens[-1:], self.big, self.small)[0]
            return None
        if self.mode == 'fullenc':
            pooled = pool_features(tokens, self.big, self.small)
            norm = pool_features(tokens.float().norm(dim=-1, keepdim=True), self.big, self.small)
            patches = (F.normalize(pooled, dim=-1) * norm).to(tokens.dtype)
        else:
            if self.paired:
                self.transport.fit(tokens[0], self.key_features)
                self.key_image = self.key_features = None
            patches = self.transport.apply(tokens[-1])[None]
        return {**output, 'x_norm_patchtokens': patches}

    def _online(self, frame, *, persistent):
        self.is_read = not persistent
        if self.is_read and self.mode == 'fullenc':
            img = self.owner.prepare(frame).to(self.owner.device)
            self.read_image = ((img - self.agg._resnet_mean) / self.agg._resnet_std)[0]
        try:
            return super()._online(frame, persistent=persistent)
        finally:
            self.read_image = None

    def close(self):
        self.pre_hook.remove()
        self.post_hook.remove()
        self.key_image = self.key_features = self.transport = None
        super().close()


def install(model, name):
    mode, width = name.split('_')
    if mode not in ('residual', 'fullenc'):
        raise ValueError(name)
    low_hw = SIZES[int(width)]
    high_hw = model.height, model.width
    if high_hw != (288, 512):
        raise ValueError('Tested input geometry is 288 x 512')
    model.local_layers = []
    model.cache_factory = partial(PairedGridCache, tuple(n // 16 for n in low_hw),
                                  tuple(n // 16 for n in high_hw))
    model.metadata['anchor_grid'] = dict(mode=mode, read_hw=list(low_hw))

    def create(owner, **kwargs):
        if owner._stream is not None:
            raise RuntimeError('Close the active stream first')
        owner._stream = AnchorGridStream(owner, mode=mode, low_hw=low_hw, mixed=True, **kwargs)
        return owner._stream

    model.create_stream = MethodType(create, model)
    return model
