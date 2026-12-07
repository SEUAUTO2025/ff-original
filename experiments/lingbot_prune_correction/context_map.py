"""Frame-conditioned low-rank correction for a deleted LingBot stage interval."""
from __future__ import annotations

import torch


def frame_features(tokens, sampled=False):
    if sampled:
        if tokens.shape[-2] != 21:
            raise ValueError("Expected the archived five special and sixteen patch tokens.")
        patches = tokens[..., 5:, :]
    else:
        ids = torch.linspace(5, tokens.shape[-2] - 1, 16, device=tokens.device).long()
        patches = tokens.index_select(-2, ids)
    return torch.cat((tokens[..., :5, :].mean(dim=-2), patches.mean(dim=-2)), dim=-1)


def coordinates(x, projection):
    return ((x - projection["mean"]) @ projection["projection"]).clamp(-4, 4)


def basis(q, c):
    c = c.expand(*q.shape[:-1], c.shape[-1])
    interaction = (q.unsqueeze(-1) * c.unsqueeze(-2)).flatten(-2)
    return torch.cat((torch.ones_like(q[..., :1]), q, c, interaction), dim=-1)


def apply_interval(tokens, weights_for_interval):
    original_dtype = tokens.dtype
    with torch.autocast(device_type=tokens.device.type, enabled=False):
        tokens = tokens.float()
        frame = frame_features(tokens)
        c = coordinates(frame, weights_for_interval["frame"]).unsqueeze(-2)
        corrected = []
        for x, r in zip((tokens[..., :5, :], tokens[..., 5:, :]),
                        weights_for_interval["regions"], strict=True):
            q = coordinates(x, r["token"])
            features = basis(q, c)
            corrected.append(x @ r["base"] + (features @ r["head"]) @ r["out"])
        return torch.cat(corrected, dim=-2).to(original_dtype)
