"""A small, trainable reader of frozen LingBot keyframe features.

The compiler fuses all four feature taps at every spatial/special token. It
does not yet compress the spatial dimension: this is the high-information
feasibility control for a later scene compiler, not a claimed final method.
Only the caller supplies past-key geometry; no query pose/depth enters here.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


GRID_H, GRID_W = 18, 32
HEIGHT, WIDTH = 288, 512
PATCHES, SPECIALS = GRID_H * GRID_W, 5
TOKENS = PATCHES + SPECIALS


def _fourier(x: torch.Tensor, bands: int = 4) -> torch.Tensor:
    frequency = (2.0 ** torch.arange(bands, device=x.device, dtype=x.dtype)) * math.pi
    phase = x.unsqueeze(-1) * frequency
    return torch.cat((x, phase.sin().flatten(-2), phase.cos().flatten(-2)), dim=-1)


def rotation_6d_to_matrix(x: torch.Tensor) -> torch.Tensor:
    """Map two column proposals to SO(3), with a finite degenerate fallback."""
    x = x.float()
    a, b = x[..., :3], x[..., 3:]
    e1 = torch.zeros_like(a)
    e1[..., 0] = 1.0
    a = torch.where(a.norm(dim=-1, keepdim=True) > 1e-6, a, e1)
    r1 = F.normalize(a, dim=-1, eps=1e-6)
    orthogonal = b - (b * r1).sum(dim=-1, keepdim=True) * r1
    # Choose the coordinate axis least parallel to r1 if b is collinear.
    axis = F.one_hot(r1.abs().argmin(dim=-1), num_classes=3).to(r1.dtype)
    fallback = axis - (axis * r1).sum(dim=-1, keepdim=True) * r1
    orthogonal = torch.where(
        orthogonal.norm(dim=-1, keepdim=True) > 1e-6, orthogonal, fallback
    )
    r2 = F.normalize(orthogonal, dim=-1, eps=1e-6)
    r3 = torch.cross(r1, r2, dim=-1)
    return torch.stack((r1, r2, r3), dim=-1)


class ReaderBlock(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.self_norm = nn.LayerNorm(width)
        self.self_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.cross_norm = nn.LayerNorm(width)
        self.cross_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 3 * width), nn.GELU(), nn.Linear(3 * width, width))

    def forward(self, x, memory):
        q = self.self_norm(x)
        x = x + self.self_attention(q, q, q, need_weights=False)[0]
        if memory is not None:
            x = x + self.cross_attention(
                self.cross_norm(x), memory, memory, need_weights=False
            )[0]
        return x + self.ffn(self.ffn_norm(x))


class DenseHead(nn.Module):
    """Two inexpensive 4x subpixel stages, outputting every native image pixel."""
    def __init__(self, width: int):
        super().__init__()
        self.expand = nn.Conv2d(width, 16 * 16, kernel_size=1)
        self.refine = nn.Conv2d(16, 16, kernel_size=3, padding=1)
        self.output = nn.Conv2d(16, 2 * 16, kernel_size=1)
        # Equal initial subpixel kernels avoid an artificial checkerboard prior.
        with torch.no_grad():
            initial = torch.empty(16, width, 1, 1)
            nn.init.kaiming_normal_(initial, nonlinearity="relu")
            self.expand.weight.copy_(initial.repeat_interleave(16, dim=0))
            self.expand.bias.zero_()
            final = torch.empty(2, 16, 1, 1).normal_(std=1e-3)
            self.output.weight.copy_(final.repeat_interleave(16, dim=0))
            self.output.bias.fill_(math.log(math.expm1(1.0)))

    def forward(self, patches):
        batch, _, channels = patches.shape
        image = patches.transpose(1, 2).reshape(batch, channels, GRID_H, GRID_W)
        image = F.gelu(F.pixel_shuffle(self.expand(image), 4))
        image = F.gelu(self.refine(image))
        raw = F.pixel_shuffle(self.output(image), 4).float()
        return F.softplus(raw[:, 0]) + 1e-4, F.softplus(raw[:, 1]) + 1e-4


class SceneReader(nn.Module):
    """Conditional pose/depth prediction at a fixed 18x32 encoder patch grid.

    ``multi`` fuses four teacher taps, ``last`` uses the last tap, and ``none``
    bypasses memory completely. A reader trained with memory can additionally
    receive ``memory=None`` for a test-time diagnostic (not a trained baseline).
    ``anchor_depth`` is an accepted, unused compatibility argument: anchor
    geometry already enters compile_memory through memory_xyz. In particular,
    this model never copies the preceding camera's depth at query pixel sites.
    """
    def __init__(self, width=128, layers=2, heads=4, memory_mode="multi"):
        super().__init__()
        if memory_mode not in {"multi", "last", "none"}:
            raise ValueError("memory_mode must be multi, last, or none")
        if width <= 0 or layers <= 0 or heads <= 0 or width % heads:
            raise ValueError("positive width/layers/heads required, and width must divide into heads")
        self.width, self.layers, self.heads = width, layers, heads
        self.memory_mode = memory_mode
        self.query_projection = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, width))
        taps = 4 if memory_mode == "multi" else 1
        self.tap_projections = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, width)) for _ in range(taps)
        ])
        self.tap_fusion = nn.Linear(taps * width, width)
        self.spatial_projection = nn.Linear(2 * 9, width, bias=False)
        self.geometry_projection = nn.Sequential(
            nn.Linear(3 * 9, width), nn.GELU(), nn.Linear(width, width)
        )
        self.age_projection = nn.Linear(9, width, bias=False)
        self.special_position = nn.Parameter(torch.empty(1, SPECIALS, width))
        self.pose_token = nn.Parameter(torch.empty(1, 1, width))
        self.memory_norm = nn.LayerNorm(width)
        self.blocks = nn.ModuleList([ReaderBlock(width, heads) for _ in range(layers)])
        self.output_norm = nn.LayerNorm(width)
        self.rotation_head = nn.Linear(width, 6)
        self.translation_head = nn.Linear(width, 3)
        self.intrinsics_head = nn.Linear(width, 4)
        self.dense_head = DenseHead(width)

        yy, xx = torch.meshgrid(
            (torch.arange(GRID_H).float() + 0.5) / GRID_H * 2 - 1,
            (torch.arange(GRID_W).float() + 0.5) / GRID_W * 2 - 1,
            indexing="ij",
        )
        self.register_buffer("spatial_features", _fourier(torch.stack((xx, yy), -1).reshape(PATCHES, 2)))
        nn.init.normal_(self.special_position, std=0.02)
        nn.init.normal_(self.pose_token, std=0.02)
        nn.init.zeros_(self.rotation_head.weight)
        with torch.no_grad():
            self.rotation_head.bias.copy_(torch.tensor([1., 0., 0., 0., 1., 0.]))
        nn.init.normal_(self.translation_head.weight, std=1e-3)
        nn.init.zeros_(self.translation_head.bias)
        nn.init.zeros_(self.intrinsics_head.weight)
        with torch.no_grad():
            self.intrinsics_head.bias.copy_(torch.tensor([
                math.log(math.expm1(0.8)), math.log(math.expm1(1.4)), 0., 0.
            ]))

    def compile_memory(self, key_features, memory_xyz):
        """[B,K,4,581,2048], [B,K,581,3] -> [B,K*581,width].

        Coordinates must be in the current anchor camera's frame, divided by
        its positive median depth. Recompile if that anchor changes. Compiler
        latency must be measured separately and amortized over key intervals.
        """
        if key_features.ndim != 5 or key_features.shape[2:] != (4, TOKENS, 2048):
            raise ValueError("key_features must have shape [B,K,4,581,2048]")
        batch, count = key_features.shape[:2]
        if count < 1 or memory_xyz.shape != (batch, count, TOKENS, 3):
            raise ValueError("memory_xyz must have shape [B,K,581,3], with K >= 1")
        dtype = self.pose_token.dtype
        if self.memory_mode == "none":
            return key_features.new_zeros((batch, count * TOKENS, self.width), dtype=dtype)
        key_features = key_features.to(dtype=dtype)
        xyz = memory_xyz.to(dtype=dtype)
        selected = range(4) if self.memory_mode == "multi" else (3,)
        projected = [
            projection(key_features[:, :, index])
            for index, projection in zip(selected, self.tap_projections)
        ]
        memory = self.tap_fusion(torch.cat(projected, dim=-1))
        spatial = self.spatial_projection(self.spatial_features.to(dtype=dtype))
        positions = torch.cat((self.special_position[0], spatial), dim=0)
        # Signed log keeps far geometry bounded without erasing its sign/scale.
        geometry = self.geometry_projection(_fourier(xyz.sign() * xyz.abs().log1p()))
        # Memory order is causal; latest key has age zero. Physical frame gaps
        # are deliberately not invented when the interface supplies no key IDs.
        ages = torch.arange(count - 1, -1, -1, device=memory.device, dtype=dtype).log1p()
        age = self.age_projection(_fourier(ages[:, None]))
        memory = memory + positions[None, None] + geometry + age[None, :, None]
        return self.memory_norm(memory).reshape(batch, count * TOKENS, self.width)

    def forward(self, query_features, memory=None, anchor_depth=None):
        if query_features.ndim != 3 or query_features.shape[1:] != (PATCHES, 1024):
            raise ValueError("query_features must have shape [B,576,1024]")
        batch = query_features.shape[0]
        dtype = self.pose_token.dtype
        patches = self.query_projection(query_features.to(dtype=dtype))
        patches = patches + self.spatial_projection(self.spatial_features.to(dtype=dtype))[None]
        tokens = torch.cat((self.pose_token.expand(batch, -1, -1), patches), dim=1)
        if self.memory_mode == "none":
            memory = None
        elif memory is not None:
            if memory.ndim != 3 or memory.shape[0] != batch or memory.shape[-1] != self.width or memory.shape[1] < 1:
                raise ValueError("memory must have shape [B,N,width] with N >= 1")
            memory = memory.to(dtype=dtype)
        for block in self.blocks:
            tokens = block(tokens, memory)
        tokens = self.output_norm(tokens)
        pose = tokens[:, 0]
        rotation = rotation_6d_to_matrix(self.rotation_head(pose))
        translation = self.translation_head(pose).float()
        camera = self.intrinsics_head(pose).float()
        intrinsics = torch.cat((F.softplus(camera[:, :2]) + 1e-4, camera[:, 2:].sigmoid()), dim=-1)
        depth, confidence = self.dense_head(tokens[:, 1:])
        return dict(depth=depth, rotation=rotation, translation=translation,
                    intrinsics=intrinsics, confidence=confidence)
