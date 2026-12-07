"""CPU structural checks with a shadow T snapshot and registered observer clocks."""

from pathlib import Path
import sys
from types import SimpleNamespace
from collections import deque
import torch

root = Path(__file__).resolve().parents[2]
for rel in [
    "baseline/lingbot-map-v2",
    "experiments/motion_writer_round1",
    "experiments/bracket_writer_round1",
]:
    sys.path.insert(0, str(root / rel))
from interleaved import InterleavedWriter


def check(mode):
    active = deque((i, i) for i in range(9))
    free = list(range(11, 8, -1))
    pages = [torch.zeros(13, 2, 576, 1)]
    pool = SimpleNamespace(
        scale=8, window=64, active=active, free=free, patch_pages=12, count=10, pool=pages
    )
    s = SimpleNamespace(
        _paged=pool,
        model=SimpleNamespace(device="cpu"),
        _count=10,
        rid=12,
        _camera=[{"key": torch.zeros(1, 1, 10, 1, 1)}],
    )
    w = InterleavedWriter(s, mode)
    w.marked = 11
    t = dict(
        t=9,
        raw=11,
        exact_sp=[(torch.ones(5, 1), 2 * torch.ones(5, 1))],
        exact_cam=[{"key": torch.full((1, 1, 1, 1, 1), 3.0)}],
        exact_patch=[torch.full_like(pages[0][0], 4)],
    )
    w.future = [t]
    w.endpoint = dict(t=8, raw=10, page=8)
    w.prep()
    assert 9 not in dict(pool.active) and not pages[0].any() and not s._camera[0]["key"].any()
    if mode.startswith("first_"):
        w.native_input = torch.zeros(1)
    else:
        w.marked = s.rid
    w.in_shadow = True
    w.prep()
    assert not w.events and len(w.future) == 1
    w.in_shadow = False
    w.prep()
    w.prep()
    assert not w.future and w.events == [(11, 12)] and pool.count == s._count == 10
    assert len(pool.active) + len(pool.free) == pool.patch_pages
    if mode.endswith(("all", "patch")):
        assert torch.all(pages[0][dict(pool.active)[9]] == 4)
    else:
        assert 9 not in dict(pool.active)
    addr, index = w.sp_addresses(9)
    changed = mode.endswith(("all", "state"))
    assert torch.all(pages[0][addr, 0, index] == int(changed))
    assert torch.all(pages[0][addr, 1, index] == int(changed) * 2)
    assert s._camera[0]["key"][0, 0, 9, 0, 0].item() == 3 * int(changed)
    assert not s._camera[0]["key"][:, :, :9].any()


for mode in (
    "before_true_patch",
    "before_true_all",
    "before_true_state",
    "first_true_all",
    "first_true_patch",
):
    check(mode)
print(
    "5/5 true-source timing and read-only-first interventions preserve clocks and isolation on CPU"
)
