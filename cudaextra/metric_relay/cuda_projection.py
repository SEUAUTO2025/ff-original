"""Fused CUDA rasterisation for dense depth reprojection."""

import torch
import triton
import triton.language as tl


@triton.jit
def _splat(projected, depth, output, n: tl.constexpr,
           height: tl.constexpr, width: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    active = index < n
    z = tl.load(depth + index, active, other=0.)
    denominator = tl.load(projected + 2 * n + index, active, other=1.)
    x = tl.div_rn(tl.load(projected + index, active, other=0.), denominator)
    y = tl.div_rn(tl.load(projected + n + index, active, other=0.), denominator)

    # Only projections within a one-pixel border can reach the output.
    valid = (active & (z > 1.e-5) & (z < float('inf'))
             & (x > -1.) & (x < width) & (y > -1.) & (y < height))
    x = tl.where(valid, x, 0.)
    y = tl.where(valid, y, 0.)
    ix = tl.floor(x).to(tl.int32)
    iy = tl.floor(y).to(tl.int32)
    # Positive FP32 depths and their int32 bit patterns have the same order.
    depth_bits = z.to(tl.int32, bitcast=True)
    for dx in tl.static_range(2):
        for dy in tl.static_range(2):
            u = ix + dx
            v = iy + dy
            weight = (1. - tl.abs(x - u.to(tl.float32))) * (1. - tl.abs(y - v.to(tl.float32)))
            inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
            tl.atomic_min(output + v * width + u, depth_bits,
                          sem='relaxed', mask=valid & inside & (weight > .02))


@triton.jit
def _finish(output, mask, n: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    active = index < n
    depth_bits = tl.load(output + index, active, other=0x7f800000)
    valid = depth_bits != 0x7f800000
    tl.store(mask + index, valid, active)
    tl.store(output + index, tl.where(valid, depth_bits, 0), active)


def splat_depth(projected, depth, shape):
    h, w = shape
    n = depth.numel()
    output = torch.full((h, w), 0x7f800000, device=depth.device, dtype=torch.int32)
    valid = torch.empty((h, w), device=depth.device, dtype=torch.bool)
    with torch.cuda.device(depth.device):
        _splat[(triton.cdiv(n, 256),)](projected, depth, output, n, h, w, 256,
                                      num_warps=4, enable_fp_fusion=False)
        _finish[(triton.cdiv(h * w, 1024),)](output, valid, h * w, 1024, num_warps=4)
    return output.view(torch.float32), valid, float(valid.float().mean())
