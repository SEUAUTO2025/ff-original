"""Shared symmetric weight reconstruction for decoder PTQ."""
MODES = {"w4a4": (4, 4), "w6a6": (6, 6), "w8a8": (8, 8), "w8a16": (8, 16)}


def fit_codes(groups, bits):
    limit = (1 << (bits - 1)) - 1
    scale = groups.abs().amax(1, keepdim=True).clamp_min(1e-12) / limit
    # Refine each scale offline with fixed quantized codes.
    for _ in range(3):
        q = (groups / scale).round().clamp_(-limit, limit)
        scale = ((groups * q).sum(1, True) / q.square().sum(1, True).clamp_min(1)).clamp_min(1e-12)
    return (groups / scale).round().clamp_(-limit, limit), scale
