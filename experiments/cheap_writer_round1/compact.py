"""Cheap committed writes for the public LingBot2 stream.

A block interval computes current features only for one actual patch per cell.
The write still produces a complete ordinary cache page. History mode transfers
within-cell detail from the last fully evaluated write. All five special tokens
are computed on this frame. The original camera/depth decoders are unchanged.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from lingbot_map2.aggregator.base import finish_global, unpack_tokens
from lingbot_map2.aggregator.stream import prepare_global
from lingbot_map2.utils.pose_enc import decode_predictions


@triton.jit
def _write(
    K,
    V,
    PAGE,
    OWNER,
    SOURCE,
    SOURCEREP,
    R1,
    R2,
    R3,
    dst,
    old,
    tm,
    base_special,
    k0,
    k1,
    v0,
    v1,
    N: tl.constexpr,
    HISTORY: tl.constexpr,
):
    # Packed Q/K/V are patches first followed by the five special rows.
    p = tl.program_id(0)
    hd = tl.program_id(1) * 256 + tl.arange(0, 256)
    head = hd // 64
    chan = hd % 64
    if p < 576:
        rep = tl.load(OWNER + p).to(tl.int32)
        use = rep
        target = (dst * 2 * 576 + p) * 1024 + hd
    else:
        use = N + p - 576
        slot = tm * 5 + p - 576
        target = ((base_special + slot // 576) * 2 * 576 + slot % 576) * 1024 + hd
    kb = K + head * k0 + use * k1
    vb = V + head * v0 + use * v1
    val = tl.load(vb + chan).to(tl.float32)
    key = tl.load(kb + chan).to(tl.float32)
    if p < 576:
        sign = tl.where(chan % 2 == 0, -1.0, 1.0)
        j = p * 64 + (chan // 2) * 2
        defreal = tl.load(R1 + j)
        defimag = tl.load(R1 + j + 1)
        key = key * defreal + sign * tl.load(kb + (chan ^ 1)).to(tl.float32) * defimag
        if HISTORY:
            s = tl.load(SOURCE + p)
            t = tl.load(SOURCEREP + p)
            oldk = PAGE + old * 2 * 576 * 1024 + head * 64
            ks = tl.load(oldk + s * 1024 + chan).to(tl.float32) * tl.load(R2 + j)
            ks += sign * tl.load(oldk + s * 1024 + (chan ^ 1)).to(tl.float32) * tl.load(R2 + j + 1)
            kt = tl.load(oldk + t * 1024 + chan).to(tl.float32) * tl.load(R3 + j)
            kt += sign * tl.load(oldk + t * 1024 + (chan ^ 1)).to(tl.float32) * tl.load(R3 + j + 1)
            key += ks - kt
            oldv = oldk + 576 * 1024
            val += tl.load(oldv + s * 1024 + chan).to(tl.float32) - tl.load(
                oldv + t * 1024 + chan
            ).to(tl.float32)
    tl.store(PAGE + target, key)
    tl.store(PAGE + target + 576 * 1024, val)


@dataclass(frozen=True)
class Config:
    first: int
    last: int
    ratio: int
    interval: int
    # plain = represent each cell by its current observed row, retaining current
    # stage input detail for dense decoder taps. history additionally transfers
    # detail of both the state update and the deposited KV.
    mode: str


class Writer:
    def __init__(self, stream, cfg):
        self.s = stream
        self.model = stream.model
        self.agg = self.model._native.aggregator
        self.cfg = cfg
        dev = self.model.device
        y, x = torch.meshgrid(
            torch.arange(18, device=dev), torch.arange(32, device=dev), indexing="ij"
        )
        ch, cw = (1, 2) if cfg.ratio == 2 else (2, 2)
        self.owner = ((y // ch) * (32 // cw) + x // cw).flatten().contiguous()
        # Bottom-right representative includes native maximum positional extent.
        self.rep = (y * 32 + x)[ch - 1 :: ch, cw - 1 :: cw].flatten().contiguous()
        self.rid = self.rep[self.owner]
        self.ids = torch.cat([self.rep.new_tensor([0, 1, 2, 3, 4]), 5 + self.rep])
        self.sparse_plan = None
        self.reference = None
        self.ncheap = 0
        self.nanchor = 0
        self.taps = {4, 11, 17, 23}
        yy = (y.flatten()[:, None] + torch.arange(-2, 3, device=dev)[None]).clamp(0, 17)
        xx = (x.flatten()[:, None] + torch.arange(-2, 3, device=dev)[None]).clamp(0, 31)
        self.neighbors = (yy[:, :, None] * 32 + xx[:, None, :]).reshape(576, 25)
        self.grid = y.flatten() * 32 + x.flatten()
        self.distance = (self.neighbors % 32 - x.flatten()[:, None]).square() + (
            self.neighbors // 32 - y.flatten()[:, None]
        ).square()

    def plan(self, pool):
        import flashinfer

        if self.sparse_plan is None:
            self.sparse_plan = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                pool.workspace, kv_layout="NHD", backend="fa2"
            )
        tokens = (pool.count + 1) * pool.special
        pages = [p for _, p in pool.pending["active"]]
        pages += list(range(pool.patch_pages, pool.patch_pages + math.ceil(tokens / pool.patches)))
        args = (
            [0, self.ids.numel()],
            [0, len(pages)],
            pages,
            [tokens % pool.patches or pool.patches],
        )
        self.sparse_plan.plan(
            *[torch.tensor(a, device=pool.device, dtype=torch.int32) for a in args],
            pool.heads,
            pool.heads,
            pool.dim,
            pool.patches,
            causal=False,
            pos_encoding_mode="NONE",
            q_data_type=pool.dtype,
            kv_data_type=pool.dtype,
        )

    def set_ref(self, entry, phase, pool):
        self.reference = dict(
            entry=entry.clone(), phase=phase.clone(), page=pool.pending["page"], keys={}
        )

    def start(self, entry, phase):
        # The selector sees only already computed current dense entry features.
        # Cross-view alignment searches a 5x5 patch neighborhood using cheap
        # feature descriptors, with a small spatial prior to stabilize repeats.
        ref = self.reference
        if self.cfg.mode == "align":
            old = F.normalize(ref["entry"][0, 0, 5:, ::16].float(), dim=-1)
            cur = F.normalize(entry[0, 0, 5:, ::16].float(), dim=-1)
            force = (cur[:, None] * old[self.neighbors]).sum(-1) - 0.012 * self.distance
            source = self.neighbors[self.grid, force.argmax(-1)]
        else:
            source = self.grid
        self.source = source
        self.sourcerep = source[self.rid]
        self.entry = entry
        phase = phase.reshape(581, -1)[5:].to(torch.complex64)
        prev = ref["phase"].reshape(581, -1)[5:].to(torch.complex64)
        self.r1 = torch.view_as_real(phase * phase[self.rid].conj()).contiguous()
        self.r2 = torch.view_as_real(phase * prev[source].conj()).contiguous()
        self.r3 = torch.view_as_real(phase * prev[self.sourcerep].conj()).contiguous()

    def lift(self, value, refname):
        # Compensate the unobserved token's dense entry activation. Optionally
        # add the prior write's high-frequency residual through this stage.
        old = self.reference
        spatial = value[:, :, 5:][:, :, self.owner] + (
            self.entry[:, :, 5:] - self.entry[:, :, 5:][:, :, self.rid]
        )
        if self.cfg.mode != "plain":
            residue = old["keys"][refname]
            spatial = spatial + residue[:, :, self.source] - residue[:, :, self.sourcerep]
        return torch.cat([value[:, :, :5], spatial], dim=2)

    def cache_ref(self, x, key):
        if self.cfg.mode != "plain":
            self.reference["keys"][key] = (x[:, :, 5:] - self.reference["entry"][:, :, 5:]).clone()

    def run(self, image):
        model = self.model
        pool = self.s._paged
        agg = self.agg
        assert pool is not None and pool.count == self.s._count
        model._stream = self.s
        if model._compiled is not None:
            torch.compiler.cudagraph_mark_step_begin()
        image = model.prepare(image).detach().to(model.device, copy=True)
        freq = self.cfg.interval
        cheap = self.reference is not None and (pool.count - 8) % freq != 0
        native = model._native
        feats = {}
        pool.begin()
        if cheap:
            self.plan(pool)
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x, sp, rope = agg.embed(image, pool.count)
                x = x.reshape(1, 1, -1, 1024)
                xx = self.ids
                for l, blk in enumerate(agg.global_blocks):
                    short = cheap and self.cfg.first <= l <= self.cfg.last
                    if l == self.cfg.first:
                        if cheap:
                            self.start(x, rope)
                            x = x.index_select(2, xx)
                            sparse_sp = sp.index_select(1, xx)
                            sparse_rope = rope.index_select(-2, xx)
                        else:
                            self.set_ref(x, rope, pool)
                    pos = sparse_sp if short else sp
                    phase = sparse_rope if short else rope
                    n = x.shape[2]
                    local = agg.frame_blocks[l](x.reshape(1, n, -1), pos=pos)[None]
                    compiled = model._compiled
                    if compiled is None:
                        packed, q, k, v = prepare_global(blk, local, phase)
                    else:
                        packed, q, k, v = compiled[l][0](local, phase)
                    if short:
                        k = k[0]
                        v = v[0]
                        assert k.stride(-1) == 1 and v.stride(-1) == 1
                        _write[(581, 4)](
                            k,
                            v,
                            pool.pool[l],
                            self.owner,
                            self.source,
                            self.sourcerep,
                            self.r1,
                            self.r2,
                            self.r3,
                            pool.pending["page"],
                            self.reference["page"],
                            pool.count,
                            pool.patch_pages,
                            k.stride(0),
                            k.stride(1),
                            v.stride(0),
                            v.stride(1),
                            self.rep.numel(),
                            self.cfg.mode != "plain",
                            num_warps=4,
                        )
                        pool.pending["written"].add(l)
                        att = self.sparse_plan.run(
                            q[0].transpose(0, 1).to(pool.dtype).contiguous(), pool.pool[l]
                        )
                    else:
                        k = unpack_tokens(k, 1, n, 5)[0, :, 0].transpose(0, 1)
                        v = unpack_tokens(v, 1, n, 5)[0, :, 0].transpose(0, 1)
                        pool.write(l, k.to(pool.dtype), v.to(pool.dtype))
                        att = pool.run(l, q[0].transpose(0, 1).to(pool.dtype))
                    z = (
                        compiled[l][1](packed, att)
                        if compiled is not None
                        else finish_global(blk, packed, att)
                    )
                    x = unpack_tokens(z, 1, n, 5)
                    in_stage = self.cfg.first <= l <= self.cfg.last
                    if l in self.taps:
                        if short:
                            feats[l] = torch.cat(
                                [self.lift(local, (l, "loc")), self.lift(x, (l, "out"))], -1
                            )
                        else:
                            feats[l] = torch.cat([local, x], -1)
                            if in_stage:
                                self.cache_ref(local, (l, "loc"))
                                self.cache_ref(x, (l, "out"))
                    if l == self.cfg.last:
                        if short:
                            x = self.lift(x, (l, "out"))
                        elif l not in self.taps:
                            self.cache_ref(x, (l, "out"))
            with torch.autocast("cuda", enabled=False):
                poses, camera = native.camera_head(feats[23].float(), self.s._camera)
                depth, conf = native.depth_head(
                    [feats[i].float() for i in (4, 11, 17, 23)],
                    images=image.float(),
                    patch_start_idx=5,
                )
            result = decode_predictions(
                dict(pose_enc=poses, depth=depth, depth_conf=conf),
                image.shape[-2:],
                output_device=self.s.output_device,
            )
            result["frame_indices"] = torch.arange(
                pool.count, pool.count + 1, device=self.s.output_device
            )
            pool.commit()
            self.s._camera = camera
            self.s._count += 1
            self.ncheap += int(cheap)
            self.nanchor += int(not cheap)
            return result
        finally:
            pool.rollback()
