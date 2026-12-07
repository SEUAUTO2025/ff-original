"""Transport a damped RGB-selected source from each endpoint at the native first read."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _source(pg, ph, p, bank, loc, j):
    a = pg + ((p * 2 + bank) * 576 + loc) * 1024
    x = tl.load(a + j).to(tl.float32)
    if bank == 0:
        q = (tl.program_id(0) * 32 + (j % 64) // 2) * 2
        x = x * tl.load(ph + q) + tl.load(a + (j ^ 1)).to(tl.float32) * tl.where(
            j % 2 == 0, -1.0, 1.0
        ) * tl.load(ph + q + 1)
    return x


@triton.jit
def _four(ptr, ia, ib, raa, rbb, ra, rb, w, pa, pb, dst, N: tl.constexpr):
    i = tl.program_id(0)
    l = tl.program_id(1)
    bank = tl.program_id(2)
    pg = tl.load(ptr + l).to(tl.pointer_type(tl.bfloat16))
    j = tl.arange(0, N)
    x0 = _source(pg, raa, pa, bank, i, j)
    x1 = _source(pg, ra, pa, bank, tl.load(ia + i), j)
    y0 = _source(pg, rbb, pb, bank, i, j)
    y1 = _source(pg, rb, pb, bank, tl.load(ib + i), j)
    x = 0.5 * (x0 + x1)
    y = 0.5 * (y0 + y1)
    tl.store(pg + ((dst * 2 + bank) * 576 + i) * 1024 + j, x + w * (y - x))


def appearance(frame):
    reduced = F.avg_pool2d(frame.reshape(1, 3, 288, 512), 4, 4)
    return reduced.reshape(3, 18, 4, 32, 4).permute(1, 3, 0, 2, 4).reshape(576, 48).contiguous()


class Neighbors:
    def __init__(self, dev):
        grid = torch.arange(576, device=dev)
        yy = grid // 32
        xx = grid % 32
        y, x = torch.meshgrid(
            torch.arange(-6, 7, device=dev), torch.arange(-6, 7, device=dev), indexing="ij"
        )
        rr = (x * x + y * y).sqrt().flatten()
        x = x.flatten()
        y = y.flatten()
        fy = yy[:, None] + y
        fx = xx[:, None] + x
        allowed = (fy >= 0) & (fy < 18) & (fx >= 0) & (fx < 32) & (rr <= 6.5)
        self.ids = (fy * 32 + fx).clamp(0, 575)
        self.distance = torch.where(allowed, rr / 6.5, float("inf"))

    def match(self, t, v):
        prior = 0.5 * (t - v).square().mean(1).median().clamp_min(1e-5)
        d = (t[:, None] - v[self.ids]).square().mean(-1) + prior * self.distance
        # Return the real spatial index, independent for each observed endpoint.
        return self.ids.gather(1, d.argmin(1, keepdim=True)).flatten()
