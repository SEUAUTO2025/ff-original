"""Run the omitted LingBot stage on a fixed subset of real, full-resolution patch tokens.

Exact persistent pages and the selected camera/patch chronology are unchanged.
The lightweight stage prediction supplies the unselected rows and the five
special outputs. Selected spatial rows receive a local neural correction.
"""
from functools import partial
import math
import os
from pathlib import Path
import re
import sys
from types import MethodType

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation/lingbot2_target_speed"))

from differential import install as install_differential
from gauge_path import CommittedAttention, combine_current, finish_pair, prepare_pair
from lingbot_map2.aggregator.base import finish_global, unpack_tokens
from lingbot_map2.aggregator.stream import prepare_global
from sparse_lift import local_field


def prepare_one(frame_block, global_block, x, spatial, temporal):
    n = x.shape[-2]
    local = frame_block(x.reshape(1, n, -1), pos=spatial).unsqueeze(1)
    return prepare_global(global_block, local, temporal)


def finish_one(block, packed, q, k, v, hist, lse, area):
    attention = combine_current(q, k, v, hist, lse, area)
    tokens = finish_global(block, packed, attention[0].transpose(0, 1))
    return unpack_tokens(tokens, 1, tokens.shape[1], 5)


def make_cells(height, width, denominator, device):
    """One output patch per cell; all selectors have identical coarse coverage."""
    cell_h, cell_w = 2, denominator // 2
    if height % cell_h or width % cell_w:
        raise ValueError(f"Cannot partition {height}x{width} into {cell_h}x{cell_w} cells")
    return (torch.arange(height * width, device=device)
            .reshape(height // cell_h, cell_h, width // cell_w, cell_w)
            .permute(0, 2, 1, 3).reshape(-1, denominator))


class SparseRecompute:
    def __init__(self, stream, base, ops, selector, denominator, seed, mix, suffix_only,
                 lift="selected", cached=False):
        self.stream, self.base, self.ops = stream, base, ops
        self.skipped = base.skipped
        self.selector, self.seed = selector, seed
        self.denominator, self.mix = denominator, mix
        self.suffix_only = suffix_only
        self.lift = lift
        self.active_starts = {a for a,b in base.starts.items() if any(i in ops for i in range(a,b+1))}
        self.suffix_entry = {}
        for a in self.active_starts:
            b = base.starts[a]
            first = min(i for i in range(a, b+1) if i in ops)
            if first > a:
                self.suffix_entry[first] = b
        self.cached = cached
        self.ref_outputs = {}
        self.random_cells = None
        self.random_frame = None
        self.owner = stream.model
        device = self.owner.device
        self.h, self.w = self.owner.height // 16, self.owner.width // 16
        self.cells = make_cells(self.h, self.w, denominator, device)
        self.cell_ids = torch.arange(len(self.cells), device=device)
        self.special_ids = torch.arange(5, device=device)
        self.area = torch.zeros(len(self.cells) + 5, device=device)
        self.area[:-5] = math.log(denominator)
        self.full_inputs, self.full_outputs = {}, {}
        self.pending_innovation, self.innovation_per_change = {}, {}
        self.history = None
        self.frame_index, self.position_count = -1, None
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(seed)
        self.stats = dict(patches=self.h * self.w, selected_patches=len(self.cells),
                          sparse_stage_calls=0, sparse_layer_calls=0, ordinary_frames=0,
                          paired_sparse_inputs=not cached, patch_lift=lift, cached_reference=cached,
                          active_stage_starts=sorted(self.active_starts), active_layer_pairs=sorted(ops),
                          local_field_geometry=("one measurement per stratum placed at canonical pgrid site "
                                                "when interpolating; measured rows overwritten at actual sites"
                                                if lift in ("cell","bilinear","shufflebilinear") else None),
                          selector=selector, random_seed=seed,
                          random_position_scope=("one draw per read, held per commit" if selector == "streamfixed" else
                                                 "one draw/map per read" if selector == "streamfresh" else
                                                 "one map per commit" if selector == "fixedrandom"
                                                 or (cached and selector == "random") else "per call"),
                          reference_layer_recomputes=0, special_outputs="unchanged shortcut")
        self.stats["stream_map_draws"] = 0
        # The standard harness captures this metadata outside its timer.
        stream.tracking_stats = self.stats

    def begin(self, layer, x):
        if self.selector == "innovation" and layer in self.base.starts and layer != min(self.base.starts):
            if layer in self.base.anchors:
                previous_compact, _ = self.base.anchors[layer]
                last = x[:, -1:]
                change = (last[0, 0, 5:, ::4].float() - previous_compact[0, 0, 5:]).square().mean(-1).sqrt()
                predicted = self.base.predict(layer, last)[0, 0, 5:].detach()
                self.pending_innovation[layer] = (predicted, change.clamp_min(1.e-4))
        self.base.begin(layer, x)
        if layer in self.ops:
            self.full_inputs[layer] = x[:, -1:].detach().clone()

    def finish(self, layer, y):
        if layer in self.base.ends and self.base.ends[layer] in self.pending_innovation:
            start = self.base.ends[layer]
            predicted, previous_change = self.pending_innovation.pop(start)
            surprise = (y[0, -1, 5:].float() - predicted.float()).square().mean(-1).sqrt()
            self.innovation_per_change[start] = surprise / previous_change
        self.base.finish(layer, y)
        if layer in self.ops:
            self.full_outputs[layer] = y[:, -1:].detach().clone()

    def select(self, x, start):
        if self.selector == "uniform":
            return self.cells[:, self.denominator // 2 + (self.denominator // 2 - 1) // 2]
        if self.selector in ("streamfixed","streamfresh"):
            if self.random_frame != self.frame_index:
                offsets = torch.randint(self.denominator, (len(self.cells),), generator=self.generator,
                                        device=x.device)
                candidate = self.cells[self.cell_ids,offsets]
                self.stats["stream_map_draws"] += 1
                if self.random_cells is None or self.selector == "streamfresh":
                    self.random_cells = candidate
                self.random_frame = self.frame_index
            return self.random_cells
        if self.selector == "fixedrandom" or (self.cached and self.selector == "random"):
            if self.random_cells is None:
                offsets = torch.randint(self.denominator, (len(self.cells),), generator=self.generator,
                                        device=x.device)
                self.random_cells = self.cells[self.cell_ids, offsets]
            return self.random_cells
        if self.selector == "random":
            offsets = torch.randint(self.denominator, (len(self.cells),),
                                    generator=self.generator, device=x.device)
        else:
            # The stage-entry state of the most recent exact committed frame is
            # already in the fitted differential baseline. Use a channel sketch
            # for scoring only. No endpoint of the current full stage is touched.
            old, _ = self.base.anchors[start]
            ref = old[0, 0, 5:, ::4]
            delta = x[0, 0, 5:, ::16].float() - ref
            if self.selector in ("residual", "anti"):
                delta = delta - delta.mean(0, keepdim=True)
            energy = delta.square().mean(-1)
            if self.selector == "innovation" and start in self.innovation_per_change:
                energy = energy * self.innovation_per_change[start].square()
            energy = energy[self.cells]
            offsets = energy.argmin(1) if self.selector == "anti" else energy.argmax(1)
        return self.cells[self.cell_ids, offsets]

    def prepare_view(self):
        pool = self.stream._paged
        if self.history is None:
            query_batches = 1 if self.cached else 2
            self.history = CommittedAttention(pool, query_batches * (5 + len(self.cells)))
        self.history.plan(pool)
        if self.position_count != self.stream._count:
            self.ref_outputs.clear()
            self.random_cells = None
            self.random_frame = None
            agg = self.owner._native.aggregator
            device = self.cells.device
            pos = agg.position_getter(1, self.h, self.w, device=device) + 1
            self.spatial = torch.cat((pos.new_zeros(1, 5, 2), pos), dim=1)
            self.temporal = agg.rope3d(1, self.h, self.w, 5, device=device,
                                       f_start=self.stream._count, f_end=self.stream._count + 1)
            self.position_count = self.stream._count

    def predict(self, layer, x):
        if layer in self.base.starts:
            if layer == min(self.base.starts):
                self.frame_index += 1
                self.stats["ordinary_frames"] += 1
            if layer not in self.active_starts:
                return self.base.predict(layer, x)
            self.stats["sparse_stage_calls"] += 1
            self.prepare_view()
            patches = self.select(x, layer)
            self.rows = torch.cat((self.special_ids, patches + 5))
            self.patches = patches + 5
            query_batches = 1 if self.cached else 2
            self.short_spatial = self.spatial.index_select(1, self.rows).expand(query_batches, -1, -1).contiguous()
            self.short_temporal = self.temporal.index_select(-2, self.rows)
            self.endpoint = self.base.predict(layer, x)
            self.current = x.index_select(2, self.rows)
        if layer not in self.ops:
            return x

        tt = self.rows
        anchor_input = self.full_inputs[layer].index_select(2, tt)
        anchor_output = self.full_outputs[layer].index_select(2, tt)
        if layer in self.suffix_entry:
            # Estimate the entry of a short tail from its predicted stage end
            # minus the known anchor update over the same retained tail.
            end = self.suffix_entry[layer]
            anchor_end = anchor_output if end == layer else self.full_outputs[end].index_select(2, tt)
            self.current = self.endpoint.index_select(2, tt) - (anchor_end - anchor_input)
        prep, finish = self.ops[layer]
        if self.cached:
            # On read-only frames the reference input, selected rows,
            # temporal slot and committed history are all constant all the way
            # until the next commit. Its paired replay is therefore reusable.
            def evaluate(source):
                packed, q, k, v = prep(source, self.short_spatial, self.short_temporal)
                hist, lse = self.history.run(self.stream._paged, layer, q)
                return finish(packed, q, k, v, hist, lse, self.area)
            if layer not in self.ref_outputs:
                self.ref_outputs[layer] = evaluate(anchor_input).clone()
                self.stats["reference_layer_recomputes"] += 1
            self.current = anchor_output + (evaluate(self.current) - self.ref_outputs[layer])
        else:
            packed, q, k, v = prep(self.current, anchor_input, self.short_spatial, self.short_temporal)
            hist, lse = self.history.run(self.stream._paged, layer, q)
            self.current = finish(packed, q, k, v, hist, lse, self.area, anchor_output)
        self.stats["sparse_layer_calls"] += 1
        if layer not in self.base.ends:
            return x
        update = self.current[:, :, 5:].to(self.endpoint.dtype)
        sampled_base = self.endpoint.index_select(2, self.patches)
        if self.mix != 1.0:
            update = torch.lerp(sampled_base, update, self.mix)
        if self.lift in ("global", "both"):
            # Estimate one channel-wise correction for the whole frame from
            # stratified patches. All five special rows preserve the cheap path.
            common = (update - sampled_base).float().mean(dim=2, keepdim=True).to(self.endpoint.dtype)
            self.endpoint = torch.cat((self.endpoint[:, :, :5], self.endpoint[:, :, 5:] + common), dim=2)
            if self.lift == "global":
                return self.endpoint
        elif self.lift in ("cell", "bilinear", "shufflebilinear"):
            with torch.autocast(self.endpoint.device.type, enabled=False):
                delta = update.float() - sampled_base.float()
                field = local_field(delta, self.h, self.w, self.lift)
                patched = (self.endpoint[:, :, 5:].float() + field).to(self.endpoint.dtype)
                self.endpoint = torch.cat((self.endpoint[:, :, :5], patched), dim=2)
        return self.endpoint.index_copy(2, self.patches, update)


def install(model, name):
    """Examples: residual8_first_512, random8s1_first_512, change4_two_512,
    half-residual8_first_512 (blend), last-residual8_first_512 (one sparse layer).
    """
    # Keep accepted spelling of previously queued single-block broadcast arms.
    name = re.sub(r"^last-(global|both)-", r"\1-last-", name)
    match = re.fullmatch(
        r"(?:(global|both|cell|bilinear|shufflebilinear)-)?(?:(early|late)-)?(?:(cached)-)?(?:(last|tail5)-)?(?:(half)-)?(residual|change|innovation|anti|uniform|fixedrandom|random|streamfixed|streamfresh)(4|8)(?:s([0-9]+))?_(first|two)_512",
        name,
    )
    if match is None or (model.height, model.width) != (288, 512):
        raise ValueError(f"Expected fixed native 512x288 budgeted selector, got {name}")
    lift, active_stage, cached, suffix_flag, blend_flag, selector, denominator, seed, stages = match.groups()
    if cached and selector not in ("uniform", "random", "fixedrandom", "streamfixed"):
        raise ValueError("Reference reuse requires the same selected patch rows between consecutive commits")
    if lift in ("cell", "bilinear", "shufflebilinear") and selector not in ("uniform", "random", "fixedrandom", "streamfixed", "streamfresh"):
        raise ValueError("Local interpolation supports uniform or random measurements per fixed stratum")
    if active_stage and stages != "two":
        raise ValueError("Early/late correction requires both cheap skipped stages")
    denominator, seed = int(denominator), int(seed or 0)
    install_differential(model, f"temporal_{stages}_512")
    agg = model._native.aggregator
    intervals = [(5, 10)] + ([(12, 16)] if stages == "two" else [])
    if active_stage:
        intervals = [intervals[0 if active_stage == "early" else 1]]
    tail = {"last": 1, "tail5": 5, None: 24}[suffix_flag]
    layers = [i for a, b in intervals for i in range(max(a, b-tail+1), b+1)]
    ops = {}
    for layer in layers:
        prep = partial(prepare_one if cached else prepare_pair, agg.frame_blocks[layer], agg.global_blocks[layer])
        finish = partial(finish_one if cached else finish_pair, agg.global_blocks[layer])
        if model._compiled is not None and os.getenv("LINGBOT_SPARSE_COMPILE", "1") != "0":
            prep = torch.compile(prep, mode="reduce-overhead")
            finish = torch.compile(finish, mode="reduce-overhead")
        ops[layer] = prep, finish

    create = model.create_stream
    def start(owner, **kw):
        stream = create(**kw)
        stream.stage_transfer = SparseRecompute(stream, stream.stage_transfer, ops, selector,
                                                denominator, seed, .5 if blend_flag else 1.,
                                                bool(suffix_flag), lift or "selected", bool(cached))
        return stream
    model.create_stream = MethodType(start, model)
    return model
