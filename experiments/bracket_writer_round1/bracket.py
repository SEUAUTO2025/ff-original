"""Publish special entries now, revisit cheap spatial writes once a right endpoint is observed.

No output is revised. The arriving full endpoint is processed without the
missing pages. Only subsequent reads see the reconstructed earlier slots.
"""

import collections
import torch
import triton
import triton.language as tl
from write import Writer as BaseWriter
from lingbot_map2.aggregator.stream import Stream


@triton.jit
def _fill(ptr, ia, ib, ra, rb, weight, pa, pb, dest, BLOCK: tl.constexpr):
    patch = tl.program_id(0)
    layer = tl.program_id(1)
    bank = tl.program_id(2)
    a = tl.load(ptr + layer).to(tl.pointer_type(tl.bfloat16))
    j = tl.arange(0, BLOCK)
    idxa = tl.load(ia + patch)
    idxb = tl.load(ib + patch)
    A = a + ((pa * 2 + bank) * 576 + idxa) * 1024
    B = a + ((pb * 2 + bank) * 576 + idxb) * 1024
    x = tl.load(A + j).to(tl.float32)
    y = tl.load(B + j).to(tl.float32)
    if bank == 0:
        q = (patch * 32 + (j % 64) // 2) * 2
        sign = tl.where(j % 2 == 0, -1.0, 1.0)
        x = x * tl.load(ra + q) + tl.load(A + (j ^ 1)).to(tl.float32) * sign * tl.load(ra + q + 1)
        y = y * tl.load(rb + q) + tl.load(B + (j ^ 1)).to(tl.float32) * sign * tl.load(rb + q + 1)
    w = tl.load(weight + patch)
    out = x + w * (y - x)
    tl.store(a + ((dest * 2 + bank) * 576 + patch) * 1024 + j, out)


class BracketWriter(BaseWriter):
    def __init__(self, stream, policy):
        super().__init__(stream, "special")
        self.policy = policy
        self.future = []
        self.endpoint = None
        self.events = []
        self.temp_count = 0

    def pose(self, p, t):
        return dict(
            t=t,
            raw=self.s.rid,
            pose=p["poses_c2w"][-1].reshape(4, 4).float().clone(),
            k=p["intrinsics"][-1].reshape(3, 3).float().clone(),
            z=p["depth"][-1].reshape(288, 512)[8::16, 8::16].reshape(-1).float().clone(),
            conf=p["depth_conf"][-1].reshape(288, 512)[8::16, 8::16].reshape(-1).float().clone(),
        )

    def drop_old(self):
        pool = self.s._paged
        left = max(pool.scale, pool.count - pool.window)
        while len(pool.active) > pool.scale and pool.active[pool.scale][0] < left:
            _, page = pool.active[pool.scale]
            del pool.active[pool.scale]
            pool.free.append(page)

    def publish(self, p):
        t = self.s._count
        target = self.pose(p, t)
        self.drop_old()
        if self.policy.startswith("oracle"):
            # Genuine target write on the same available history. Save its page,
            # then restore live chronology and camera before publishing any
            # approximation. This extra full call is evaluation-only.
            pool = self.s._paged
            active = pool.active.copy()
            free = pool.free.copy()
            cam = self.s._camera
            assert pool.pending is None and self.s.ready
            try:
                Stream.online(self.s, self.frame, persistent=True)
                dest = dict(pool.active)[t]
                target["exact_patch"] = [v[dest].clone() for v in pool.pool]
                if self.policy == "oracle_all":
                    psp, osp = self.sp_addresses(t)
                    target["exact_sp"] = [
                        (v[psp, 0, osp].clone(), v[psp, 1, osp].clone()) for v in pool.pool
                    ]
                    target["exact_cam"] = [
                        {k: v[:, :, t : t + 1].clone() for k, v in bank.items()}
                        for bank in self.s._camera
                    ]
            finally:
                assert pool.pending is None
                pool.active = active
                pool.free = free
                pool.count = t
                self.s._count = t
                self.s._camera = cam
        super().publish(p)
        self.future.append(target)
        assert self.s._count == t + 1 and t not in dict(self.s._paged.active)

    def mapping(self, T, end):
        # Express target patches in endpoint's original camera, then identify
        # whether the actual endpoint depth supports the projected surface.
        pt = T["pose"]
        pe = end["pose"]
        R = pe[:3, :3].T
        K = T["k"]
        rays = (self.uv[:, :2] - K[:2, 2]) / K.diag()[:2]
        xyz = torch.cat([rays, self.uv[:, 2:]], dim=1) * T["z"][:, None]
        xyz = xyz @ (R @ pt[:3, :3]).T + (R @ (pt[:3, 3] - pe[:3, 3]))
        proj = xyz @ end["k"].T
        uv = proj[:, :2] / proj[:, 2:].clamp_min(1e-6)
        xx, yy = (uv / 16).floor().long().unbind(1)
        valid = (xx >= 0) & (xx < 32) & (yy >= 0) & (yy < 18) & (xyz[:, 2] > 0) & (T["conf"] > 0)
        ix = torch.where(valid, yy * 32 + xx, self.grid)
        zerr = (xyz[:, 2].clamp_min(1e-6).log() - end["z"][ix].clamp_min(1e-6).log()).abs()
        # Confidence from a valid projection and real endpoint depth, not GT.
        support = torch.where(valid & (end["conf"][ix] > 0), torch.exp(-12 * zerr), 0.0)
        return ix, support

    def correct_special(self, T, A, B, w):
        pool = self.s._paged
        t = T["t"]
        ia = A["t"]
        ib = B["t"]
        dp, do = self.sp_addresses(t)
        ap, ao = self.sp_addresses(ia)
        bp, bo = self.sp_addresses(ib)
        R = self.phase(t)[:5]
        ta = R * self.phase(ia)[:5].conj()
        tb = R * self.phase(ib)[:5].conj()
        for pages in pool.pool:
            left = pages[ap, 0, ao].float().reshape(5, 16, 32, 2).contiguous()
            right = pages[bp, 0, bo].float().reshape(5, 16, 32, 2).contiguous()
            key = torch.lerp(
                torch.view_as_complex(left) * ta[:, None],
                torch.view_as_complex(right) * tb[:, None],
                w,
            )
            pages[dp, 0, do] = torch.view_as_real(key).flatten(-2).to(pool.dtype)
            pages[dp, 1, do] = torch.lerp(pages[ap, 1, ao].float(), pages[bp, 1, bo].float(), w).to(
                pool.dtype
            )
        for bank in self.s._camera:
            for tensor in bank.values():
                # This frame already emitted its output. Change only its retained
                # camera history entry, leave the right endpoint byte-for-byte alone.
                tensor[:, :, t : t + 1].copy_(
                    torch.lerp(
                        tensor[:, :, ia : ia + 1].float(), tensor[:, :, ib : ib + 1].float(), w
                    )
                )

    def materialize(self, T, A, B):
        pool = self.s._paged
        dst = pool.free.pop()
        if self.policy.startswith("oracle"):
            for page, exact in zip(pool.pool, T["exact_patch"]):
                page[dst].copy_(exact)
            if self.policy == "oracle_all":
                t = T["t"]
                pp, px = self.sp_addresses(t)
                for page, (k, v) in zip(pool.pool, T["exact_sp"]):
                    page[pp, 0, px] = k
                    page[pp, 1, px] = v
                for bank, target in zip(self.s._camera, T["exact_cam"]):
                    for name, v in bank.items():
                        v[:, :, t : t + 1].copy_(target[name])
            pool.active = collections.deque(sorted([*pool.active, (T["t"], dst)]))
            assert len(pool.active) + len(pool.free) == pool.patch_pages
            return
        ia, sa = self.mapping(T, A)
        ib, sb = self.mapping(T, B)
        w = (T["raw"] - A["raw"]) / (B["raw"] - A["raw"])
        assert 0 < w < 1
        rel = torch.full_like(sa, w)
        if self.policy == "delayedA":
            rl = torch.zeros_like(sa)
        elif self.policy == "delayedB":
            rl = torch.ones_like(sa)
        elif self.policy == "static":
            ia = self.grid
            ib = self.grid
            rl = rel
        elif self.policy == "mean":
            rl = rel
        else:
            total = (1 - w) * sa + w * sb
            rl = torch.where(total > 1e-3, w * sb / total.clamp_min(1e-6), rel)
        R = self.phase(T["t"])[5:]
        qa = torch.view_as_real(R * self.phase(A["t"])[5:][ia].conj()).contiguous()
        qb = torch.view_as_real(R * self.phase(B["t"])[5:][ib].conj()).contiguous()
        _fill[(576, 24, 2)](self.pointers, ia, ib, qa, qb, rl, A["page"], B["page"], dst, 1024)
        if self.policy == "bracket_state":
            self.correct_special(T, A, B, w)
        pool.active = collections.deque(sorted([*pool.active, (T["t"], dst)]))
        assert len(pool.active) + len(pool.free) == pool.patch_pages

    def remember(self, p):
        pool = self.s._paged
        super().remember(p)
        full = self.pose(p, pool.count - 1)
        full["page"] = dict(pool.active)[full["t"]]
        if self.future:
            self.drop_old()
            A = self.endpoint
            for T in self.future:
                assert A["t"] < T["t"] < full["t"] and T["t"] not in dict(pool.active)
                # Native window would already have aged these pages out.
                if T["t"] < max(pool.scale, pool.count - pool.window):
                    continue
                if self.policy == "stateonly":
                    self.correct_special(
                        T, A, full, (T["raw"] - A["raw"]) / (full["raw"] - A["raw"])
                    )
                elif self.policy != "nospatial":
                    self.materialize(T, A, full)
                self.events.append((T["raw"], full["raw"]))
            self.future.clear()
        self.endpoint = full
