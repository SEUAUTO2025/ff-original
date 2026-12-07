"""Estimate the missing block's temporal increment relative to a prior committed frame."""

from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/lingbot_prune_streaming/history"
PATCHES, SPECIAL, CHANNELS = 576, 5, 1024
SAMPLE = torch.linspace(SPECIAL, SPECIAL + PATCHES - 1, 64).long() - SPECIAL


def quadrants(patch_ids):
    row, col = patch_ids // 32, patch_ids % 32
    return (row >= 9).long() * 2 + (col >= 16).long()


class SpatialSummary:
    """The same 5 special vectors and four sampled-quadrant means for CPU and live frames."""
    def __init__(self, device, sampled=False):
        ids = SAMPLE.to(device)
        active = ids if sampled else torch.arange(PATCHES, device=device)
        self.groups = quadrants(active)
        # The fitting archive uses the flattened positions in SAMPLE, in ascending order.
        positions = torch.arange(len(ids),device=device) if sampled else ids
        self.sample_groups = [positions[quadrants(ids) == q] + SPECIAL for q in range(4)]
        self.width = len(active) + SPECIAL

    def reduce(self, x):
        if x.shape[-2:] != (self.width, CHANNELS):
            raise ValueError(f"Expected token shape {(self.width, CHANNELS)}, found {tuple(x.shape[-2:])}")
        pooled = torch.stack([x.index_select(-2,ids).mean(-2) for ids in self.sample_groups],dim=-2)
        return torch.cat((x[..., :SPECIAL, :], pooled), dim=-2)

    def expand(self, changes):
        patches = changes[..., SPECIAL:, :].index_select(-2,self.groups)
        return torch.cat((changes[..., :SPECIAL, :],patches), dim=-2)


def estimate_delta(delta, weights):
    special, patch = delta[..., :SPECIAL, :], delta[..., SPECIAL:, :]
    z_special = (special @ weights["special_in"]) @ weights["special_out"]
    z_patch = (patch @ weights["patch_in"]) @ weights["patch_out"]
    return torch.cat((z_special,z_patch), dim=-2)


class HistoryMap:
    def __init__(self, weights, mode="last"):
        if mode not in ("last","off","lag2"):
            raise ValueError(mode)
        self.weights = weights
        self.base = weights["base"]
        self.mode = mode
        self.spatial = SpatialSummary(self.base.device)
        self.reset()

    @classmethod
    def load(cls, device, mode="last", path=None):
        weights = torch.load(path or OUT/"map.pt", map_location=device, weights_only=True)
        return cls(weights,mode)

    def reset(self):
        self.commits = []
        self.pending = None
        self.persistent = None

    def begin(self,persistent):
        if self.persistent is not None:
            raise RuntimeError("Unclosed arrival in correction state")
        self.persistent = bool(persistent)

    def __rmatmul__(self, raw):
        if self.persistent is None:
            raise RuntimeError("Call begin(persistent) before forwarding an arrival")
        if raw.shape[0] != 1 or raw.ndim != 4:
            raise ValueError("Expected a single stream, framed as (1,T,N,C)")
        with torch.autocast(device_type=raw.device.type,enabled=False):
            x = raw.float()
            out = x @ self.base
            current = self.spatial.reduce(x[0])
            if self.persistent:
                self.pending = current[-2:].detach().clone()
            lag = 2 if self.mode == "lag2" else 1
            # Bootstrap is a single joint batch: initial frames keep the common static output.
            if self.mode == "off" or current.shape[0] != 1 or len(self.commits) < lag:
                return out
            delta = current - self.commits[-lag]
            return out + self.spatial.expand(estimate_delta(delta,self.weights))[None]

    def finish(self):
        if self.persistent is None:
            raise RuntimeError("Call begin before finish")
        if self.pending is not None:
            self.commits = (self.commits + list(self.pending.unbind(0)))[-2:]
        self.abort()

    def abort(self):
        self.pending = None
        self.persistent = None


def install_history(model, mode="last", stage=10, path=None):
    if stage != 10 or set(range(5,11)) - set(model.pruning_skip):
        raise ValueError("The calibration is for a complete removed interval [5,10]")
    if any(s in model.pruning_skip for s in range(5)) or stage not in model.pruning_maps:
        raise ValueError("The calibration requires an intact prefix before stage 5")
    device = model.pruning_maps[stage][0].device
    correction = HistoryMap.load(device,mode,path=path)
    model.pruning_maps[stage] = [correction]
    return correction
