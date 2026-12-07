import torch
from visual import _four

torch.set_num_threads(1)
torch.manual_seed(77)
pages = torch.randn(3, 2, 576, 1024, dtype=torch.bfloat16)
ptr = torch.tensor([pages.data_ptr()], dtype=torch.long)
i = torch.arange(2)
a = torch.tensor([3, 575])
b = torch.tensor([500, 1])
angle = torch.randn(4, 2, 32)
phase = torch.polar(torch.ones_like(angle), angle)
rot = torch.view_as_real(phase)


def get(page, index, p):
    key = pages[page, 0, index].float().reshape(2, 16, 32, 2).contiguous()
    dec = torch.view_as_real(torch.view_as_complex(key) * phase[p, :, None, :]).reshape(2, 1024)
    return torch.stack([dec, pages[page, 1, index].float()])


left = 0.5 * (get(0, i, 0) + get(0, a, 2))
right = 0.5 * (get(1, i, 1) + get(1, b, 3))
expect = (left + 0.32 * (right - left)).bfloat16()
_four[(2, 1, 2)](
    ptr,
    a,
    b,
    rot[0].contiguous(),
    rot[1].contiguous(),
    rot[2].contiguous(),
    rot[3].contiguous(),
    0.32,
    0,
    1,
    2,
    1024,
)
d = (pages[2, :, :2].float() - expect.float()).abs()
assert float(d.max()) <= 0.016
print("complex reference max absolute error", float(d.max()), "mean", float(d.mean()))
