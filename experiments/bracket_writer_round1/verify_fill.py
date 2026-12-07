"""Numerical check of packed multihead KV rotation against a complex-valued reference."""

from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "experiments/motion_writer_round1"))
sys.path.insert(0, str(root / "baseline/lingbot-map-v2"))
import torch
from bracket import _fill

torch.manual_seed(6)
torch.set_num_threads(2)
storage = torch.randn(3, 2, 576, 1024, dtype=torch.bfloat16)
pointer = torch.tensor([storage.data_ptr()], dtype=torch.int64)
ia = torch.tensor([17, 575])
ib = torch.tensor([575, 2])
rad = torch.randn(2, 2, 32)
phase = torch.polar(torch.ones_like(rad), rad)
ra, rb = torch.view_as_real(phase).unbind(0)
w = torch.tensor([0.021, 0.75])


def rephase(v, angle):
    z = torch.view_as_complex(v.float().view(-1, 16, 32, 2))
    return torch.view_as_real(z * angle[:, None, :]).reshape(-1, 1024)


ka = rephase(storage[0, 0, ia], phase[0])
kb = rephase(storage[1, 0, ib], phase[1])
va = storage[0, 1, ia].float()
vb = storage[1, 1, ib].float()
expected = torch.stack([ka + (kb - ka) * w[:, None], va + (vb - va) * w[:, None]]).bfloat16()
_fill[(2, 1, 2)](pointer, ia, ib, ra.contiguous(), rb.contiguous(), w, 0, 1, 2, 1024)
diff = (storage[2, :, :2].float() - expected.float()).abs()
assert (diff <= 0.016).all(), diff.max()
print(
    "max_abs",
    diff.max().item(),
    "mean_abs",
    diff.mean().item(),
    "exact",
    float((diff == 0).float().mean()),
)
