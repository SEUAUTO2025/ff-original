"""Causal, stateless neural readout of high-frequency RGB after the coarse model has returned a pose and depth."""
import math
from functools import lru_cache
from types import MethodType

import numpy as np
import torch
from torch.nn import functional as F

from grid import SIZES
from region_policy import Anchor, anchor_mismatch, sampled


HEIGHT, WIDTH = 288, 512
TILE_H, TILE_W = 48, 64
STEP = 8
RH, RW = TILE_H // STEP, TILE_W // STEP


@lru_cache(maxsize=12)
def coordinates(device):
    # Eight-pixel spacing gives four sub-patch phases of the original 16-pixel patch embedding.
    ids = torch.arange(48, device=device)
    y = ids[:, None] // 8 * TILE_H + (torch.arange(-1, RH + 1, device=device) + .5) * STEP
    x = ids[:, None] % 8 * TILE_W + (torch.arange(-1, RW + 1, device=device) + .5) * STEP
    return y, x


def patch_grid(y, x, hw):
    """Sample 16x16 *source* pixels about the same physical rays in a native or reduced image."""
    offset = torch.arange(16, device=y.device) - 7.5
    py = (2 * y[:, :, None] / HEIGHT - 1 + 2 * offset / hw[0]).flatten(1)
    px = (2 * x[:, :, None] / WIDTH - 1 + 2 * offset / hw[1]).flatten(1)
    return torch.stack((px[:, None, :].expand(-1, py.shape[1], -1),
                        py[:, :, None].expand(-1, -1, px.shape[1])), dim=-1)


def get_patches(rgb, y, x):
    grid = patch_grid(y, x, rgb.shape[-2:])
    return F.grid_sample(rgb.expand(len(y), -1, -1, -1), grid, mode='bilinear',
                         padding_mode='border', align_corners=False)


def phases(rope, y, x, hw):
    # Angular positions are physical pixel centres in the current full view.
    # The upstream DINO also normalizes the y/x axes according to its configured image lattice.
    den = (hw[0], hw[1]) if rope.normalize_coords == 'separate' else (max(hw),) * 2 if rope.normalize_coords == 'max' else (min(hw),) * 2
    yy = (y / HEIGHT * hw[0] / den[0])[:, :, None].expand(-1, -1, x.shape[1])
    xx = (x / WIDTH * hw[1] / den[1])[:, None, :].expand(-1, y.shape[1], -1)
    pos = 2 * torch.stack((yy, xx), dim=-1).flatten(1, 2).to(rope.dtype) - 1
    angle = (2 * math.pi * pos[..., None] / rope.periods).flatten(-2).tile(1, 1, 2)
    return angle[:, None].sin(), angle[:, None].cos()


def descriptors(agg, rgb, low_hw, tiles, *, rgb_only):
    y_all, x_all = coordinates(rgb.device)
    y, x = y_all[tiles], x_all[tiles]
    low_rgb = F.interpolate(rgb, low_hw, mode='bilinear', align_corners=False, antialias=True)
    packed = torch.cat((get_patches(low_rgb, y, x), get_patches(rgb, y, x)))
    if rgb_only:
        # A 4x4 colour layout per 16x16 patch, followed by the exact same local solver.
        pooled = F.avg_pool2d(packed, 4)
        result = pooled.reshape(len(packed), 3, RH + 2, 4, RW + 2, 4)
        result = result.permute(0, 2, 4, 1, 3, 5).reshape(len(packed), -1, 48)
    else:
        encoder = agg.patch_embed
        normalized = (packed - agg._resnet_mean[0]) / agg._resnet_std[0]
        tokens, _ = encoder.prepare_tokens_with_masks(normalized)
        low_phase = phases(encoder.rope_embed, y, x, low_hw)
        high_phase = phases(encoder.rope_embed, y, x, (HEIGHT, WIDTH))
        sincos = tuple(torch.cat(pair) for pair in zip(low_phase, high_phase))
        block = encoder.blocks[0]
        # Sidecar has tile-local attention and native full-image angles. The coarse model's
        # compiled forward and history buffers are untouched.
        result = type(block).forward(block, tokens, sincos)[:, encoder.n_storage_tokens + 1:, ::8]
    result = F.normalize(result.float(), dim=-1).reshape(len(packed), RH + 2, RW + 2, -1)
    return result.chunk(2), y, x


def response(low, high, support_z):
    """Each centre fits a ridge response within its 3x3 coarse observations; only the feature delta is applied."""
    neighbours = low.permute(0, 3, 1, 2).unfold(2, 3, 1).unfold(3, 3, 1)
    neighbours = neighbours.permute(0, 2, 3, 4, 5, 1).flatten(3, 4)
    centered = neighbours - neighbours.mean(-2, keepdim=True)
    gram = centered @ centered.transpose(-1, -2)
    ridge = gram.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-5) * .20
    matrix = gram + ridge[..., None, None] * torch.eye(9, device=gram.device)
    target = support_z.unfold(1, 3, 1).unfold(2, 3, 1).flatten(3)
    right = target - target.mean(-1, keepdim=True)
    weights = torch.linalg.solve_ex(matrix, right[..., None]).result
    delta = (high - low)[:, 1:-1, 1:-1]
    predicted = ((delta[..., None, :] @ centered.transpose(-1, -2)) @ weights)[..., 0, 0]
    predicted = predicted - predicted.mean((1, 2), keepdim=True)
    bound = target.std(-1, unbiased=False).clamp_max(.12)
    return predicted.clamp(min=-bound, max=bound)


def refine(agg, rgb, depth, tiles, low_hw, *, rgb_only=False):
    rgb = rgb.reshape(1, 3, HEIGHT, WIDTH).float()
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=rgb.is_cuda and not rgb_only):
        (low, high), y, x = descriptors(agg, rgb, low_hw, tiles, rgb_only=rgb_only)
    # Mean log-depth in the same 8x8 physical neighbourhood as each descriptor centre.
    sub = F.avg_pool2d(depth.reshape(1, 1, HEIGHT, WIDTH).float().clamp_min(1e-6).log(), STEP)[0, 0]
    support = sub[y.long().div(STEP, rounding_mode='floor').clamp(0, sub.shape[0] - 1)[:, :, None],
                  x.long().div(STEP, rounding_mode='floor').clamp(0, sub.shape[1] - 1)[:, None, :]]
    delta = response(low, high, support)
    correction = F.interpolate(delta[:, None], size=(TILE_H, TILE_W), mode='bilinear', align_corners=False)[:, 0]
    iy = tiles[:, None, None] // 8 * TILE_H + torch.arange(TILE_H, device=depth.device)[None, :, None]
    ix = tiles[:, None, None] % 8 * TILE_W + torch.arange(TILE_W, device=depth.device)[None, None, :]
    output = depth.clone()
    output[iy, ix] = (depth[iy, ix].float() * correction.exp()).to(depth.dtype)
    return output


class NeuralReadout:
    def __init__(self, stream, model, route, budget, rgb_only, low_hw):
        self.stream, self.model = stream, model
        self.run, self.route, self.budget = stream.online, route, budget
        self.low_hw, self.rgb_only, self.anchor = low_hw, rgb_only, None
        stream.coarse_depth_read = None
        stream.selected = torch.empty(0, dtype=torch.long, device=model.device)
        stream.tracking_stats = dict(post_neural_reads=0, selected_tiles=budget,
                                     descriptors_per_read=2 * budget * (RH + 2) * (RW + 2))

    @torch.inference_mode()
    def online(self, frame, *, persistent=True):
        pred = self.run(frame, persistent=persistent)
        if pred is None:
            return None
        device = self.model.device
        rgb = self.model.prepare(frame)[0, -1].to(device).float()
        z = torch.as_tensor(pred['depth'][-1], device=device).reshape(HEIGHT, WIDTH)
        camera = torch.as_tensor(pred['poses_c2w'][-1], device=device).reshape(4, 4).float()
        self.stream.coarse_depth_read = z
        if persistent:
            intrinsics = torch.as_tensor(pred['intrinsics'][-1], device=device).reshape(3, 3)
            self.anchor = Anchor(z.clone(), rgb.clone(), intrinsics.clone(), camera.clone())
            self.stream.selected = self.stream.selected[:0]
            return pred
        if self.route == 'fixed':
            tiles = torch.tensor([3, 14, 24, 33, 44], device=device)[:self.budget]
        else:
            score = anchor_mismatch(sampled(rgb), sampled(z), camera, self.anchor)
            tiles = score.argsort(descending=True, stable=True)[:self.budget]
            if self.route == 'shift':
                tiles = (tiles // 8 + 3) % 6 * 8 + (tiles % 8 + 4) % 8
        self.stream.selected = tiles
        depth = refine(self.model._native.aggregator, rgb, z, tiles, self.low_hw, rgb_only=self.rgb_only)
        full = depth.reshape(pred['depth'].shape)
        pred['depth'] = full.cpu().numpy() if isinstance(pred['depth'], np.ndarray) else full.to(pred['depth'].device)
        self.stream.tracking_stats['post_neural_reads'] += 1
        return pred


def install(model, name):
    import fast_region

    label, width = name.split('_')
    rgb_only = label.startswith('rgb')
    label = label.removeprefix('rgb')
    budget = int(label[-1])
    route = label[:-1]
    if route not in ('memory', 'shift', 'fixed') or budget not in (2, 5) or width != '384':
        raise ValueError(name)
    fast_region.install(model, 'uniform_' + width)
    base = model.create_stream

    def create(owner, **kwargs):
        stream = base(**kwargs)
        stream.online = NeuralReadout(stream, owner, route, budget, rgb_only, SIZES[int(width)]).online
        return stream

    model.create_stream = MethodType(create, model)
    return model
