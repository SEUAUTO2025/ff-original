"""At a full right endpoint, let every attention layer see repaired older writes.

Matched outputs stay immutable. All early controls observe the exact same
prefix up to B-1. In the deployable path B's actual current K/V are consumed
only between its ordinary K/V projection and its attention at that layer.
"""

from pathlib import Path
import collections, sys
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/bracket_writer_round1"))
from bracket import BracketWriter, _fill
from write import attempt
from visual import _four, appearance, Neighbors


class InterleavedWriter(BracketWriter):
    def __init__(self, s, stage):
        self.first_reader = stage.startswith("first_")
        if self.first_reader:
            stage = "before_" + stage.removeprefix("first_")
        self.native_input = None
        self.visual_jobs = []
        self.neighbors = None
        mapped = {
            "before_true_all": "oracle_all",
            "before_true_patch": "oracle_patch",
            "before_true_state": "oracle_all",
        }
        super().__init__(s, mapped.get(stage, "nospatial"))
        self.stage = stage
        self.hook_pool = None
        self.repair_data = []
        self.in_shadow = False
        self.marked = -1
        self.passed = []
        self.proxy_failures = 0

    @property
    def frame(self):
        return self.current

    @frame.setter
    def frame(self, im):
        self.marked = self.s.rid
        self.current = im

    def pose(self, p, t):
        out = super().pose(p, t)
        if self.stage == "before_visual":
            out["rgb_features"] = appearance(self.current)
        return out

    def publish(self, p):
        self.in_shadow = True
        try:
            super().publish(p)
        finally:
            self.in_shadow = False

    def prep(self):
        # Called just before the native B writes its free page or runs attention.
        # Transient refreshes read the unresolved state before the next mandatory B.
        pool = self.s._paged
        if self.in_shadow or not self.future:
            return
        if self.first_reader:
            if self.native_input is None:
                return
        elif self.marked != self.s.rid:
            return
        self.drop_old()
        A = self.endpoint
        now = self.s._count
        old = self.future
        self.future = []
        self.repair_data = []
        self.visual_jobs = []
        proxy = None
        if self.stage == "before_visual":
            if self.neighbors is None:
                self.neighbors = Neighbors(self.s.model.device)
            reader_features = appearance(self.native_input if self.first_reader else self.current)
        if self.stage in ("before_proj", "before_B"):
            q = attempt(self.s, self.native_input if self.first_reader else self.current)
            if q is not None:
                proxy = self.pose(q, now)
            else:
                self.proxy_failures += 1
        for T in old:
            assert A["t"] < T["t"] < now and self.s.rid > T["raw"]
            if T["t"] < max(pool.scale, pool.count - pool.window):
                continue
            if self.stage == "before_true_state":
                # Target was natively recorded at its own arrival but hidden.
                pp, px = self.sp_addresses(T["t"])
                for page, (k, v) in zip(pool.pool, T["exact_sp"]):
                    page[pp, 0, px] = k
                    page[pp, 1, px] = v
                for bank, target in zip(self.s._camera, T["exact_cam"]):
                    for name, v in bank.items():
                        v[:, :, T["t"] : T["t"] + 1].copy_(target[name])
            elif self.stage.startswith("before_true"):
                self.materialize(T, A, None)
            else:
                dst = pool.free.pop()
                pool.active = collections.deque(sorted([*pool.active, (T["t"], dst)]))
                assert len(pool.active) + len(pool.free) == pool.patch_pages
                w = (T["raw"] - A["raw"]) / (self.s.rid - A["raw"])
                if self.stage == "before_A":
                    ia, _ = self.mapping(T, A)
                    ib = self.grid
                    weight = torch.zeros_like(T["z"])
                elif self.stage in ("before_static", "before_Rgrid"):
                    ia = ib = self.grid
                    weight = torch.full_like(T["z"], 1.0 if self.stage == "before_Rgrid" else w)
                elif self.stage == "before_visual":
                    ia = self.neighbors.match(T["rgb_features"], A["rgb_features"])
                    ib = self.neighbors.match(T["rgb_features"], reader_features)
                    weight = None
                else:
                    ia, support_a = self.mapping(T, A)
                    if proxy is None:
                        ib = self.grid
                        support_b = torch.zeros_like(support_a)
                    else:
                        ib, support_b = self.mapping(T, proxy)
                    if self.stage == "before_B":
                        weight = torch.ones_like(support_a)
                    else:
                        den = (1 - w) * support_a + w * support_b
                        weight = torch.where(den > 1e-3, w * support_b / den.clamp_min(1e-6), w)
                target = self.phase(T["t"])[5:]
                ra = torch.view_as_real(target * self.phase(A["t"])[5:][ia].conj()).contiguous()
                rb = torch.view_as_real(target * self.phase(now)[5:][ib].conj()).contiguous()
                if self.stage == "before_visual":
                    raa = torch.view_as_real(target * self.phase(A["t"])[5:].conj()).contiguous()
                    rbb = torch.view_as_real(target * self.phase(now)[5:].conj()).contiguous()
                    self.visual_jobs.append((ia, ib, raa, rbb, ra, rb, w, A["page"], dst))
                elif self.stage == "before_A":
                    # A alone is already available, so this fair control can patch
                    # every layer with a single launch before B begins.
                    _fill[(576, 24, 2)](
                        self.pointers, ia, ia, ra, ra, weight, A["page"], A["page"], dst, 1024
                    )
                else:
                    self.repair_data.append((ia, ib, ra, rb, weight, A["page"], dst))
            self.events.append((T["raw"], self.s.rid))
        if self.events and self.events[-1][1] == self.s.rid:
            self.passed.append([self.s.rid, 0])

    def remember(self, p):
        # Previous B's hooks only live for its 24 layers, not native read-only passes.
        if self.passed and self.passed[-1][0] == self.s.rid:
            assert self.passed[-1][1] == 24, self.passed[-1]
        self.repair_data = []
        super().remember(p)
        if self.hook_pool is not None:
            return
        pool = self.hook_pool = self.s._paged
        self.orig_begin = pool.begin
        self.orig_write = pool.write

        def begin():
            self.prep()
            return self.orig_begin()

        def write(l, k, v):
            out = self.orig_write(l, k, v)
            if self.passed and self.passed[-1][0] == self.s.rid and not self.in_shadow:
                self.passed[-1][1] += 1
                bpage = pool.pending["page"]
                for ia, ib, ra, rb, w, apage, dst in self.repair_data:
                    # Genuine B K/V at this specific layer are freshly written,
                    # and before the ensuing cache attention of native B.
                    _fill[(576, 1, 2)](
                        self.pointers[l : l + 1], ia, ib, ra, rb, w, apage, bpage, dst, 1024
                    )
                for ia, ib, raa, rbb, ra, rb, w, apage, dst in self.visual_jobs:
                    _four[(576, 1, 2)](
                        self.pointers[l : l + 1],
                        ia,
                        ib,
                        raa,
                        rbb,
                        ra,
                        rb,
                        w,
                        apage,
                        bpage,
                        dst,
                        1024,
                    )
            return out

        pool.begin = begin
        pool.write = write
        self.orig_online = self.s._online

        def online(frame, *, persistent):
            self.native_input = frame
            try:
                return self.orig_online(frame, persistent=persistent)
            finally:
                if not self.in_shadow and self.passed and self.passed[-1][0] == self.s.rid:
                    assert self.passed[-1][1] == 24, self.passed[-1]
                    self.repair_data = []
                    self.visual_jobs = []
                self.native_input = None

        self.s._online = online

    def close(self):
        # These hooks were installed on private stream/pool instances. Restoring
        # already-bound methods into the instance dictionary would create cycles
        # that keep whole GPU page pools alive across independent benchmarks.
        if self.hook_pool is not None:
            self.s.__dict__.pop("_online", None)
            for key in ("begin", "write", "run", "prefix_last"):
                self.hook_pool.__dict__.pop(key, None)
            self.orig_online = self.orig_begin = self.orig_write = None
            self.hook_pool = None
        self.current = None
        self.native_input = None
        self.prev = self.cur = self.endpoint = None
        self.future.clear()
        self.repair_data.clear()
        self.visual_jobs.clear()
        self.s = None
