"""Exercise routing and normalization on the native 18x32 lattice with tiny CPU blocks."""
from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from sparse_recompute import SparseRecompute, finish_one, make_cells, prepare_one
from differential import Differential
from gauge_path import finish_pair, prepare_pair
from gauge_path_audit import Reference
from lingbot_map2.layers.block import Block


@torch.no_grad()
def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    n, channels, heads = 576, 64, 4
    device = torch.device("cpu")
    aggregator = SimpleNamespace(
        position_getter=lambda b, h, w, device: torch.zeros(b, h*w, 2, device=device, dtype=torch.long),
        rope3d=lambda *a, **kw: torch.ones(1, 1, n+5, channels//heads//2, dtype=torch.complex64),
    )
    model = SimpleNamespace(height=288, width=512, device=device, _native=SimpleNamespace(aggregator=aggregator))
    stream = SimpleNamespace(model=model, _count=8, _paged=None)
    ref = Reference()
    ref.kv = [(torch.rand(1, heads, 19, channels//heads), torch.rand(1, heads, 19, channels//heads)) for _ in range(7)]
    blocks = {i: (Block(channels, heads).eval(), Block(channels, heads).eval()) for i in (5, 6)}
    a, mid, target, query = torch.randn(4, 1, 1, n+5, channels).unbind()
    outputs = {}
    stats = []
    for budget in (4, 8):
        cells = make_cells(18, 32, budget, device)
        assert torch.equal(cells.flatten().sort().values, torch.arange(n))
        for selector in ("uniform", "random", "fixedrandom", "change", "innovation", "residual", "anti"):
            lifts = ("selected", "global", "both", "cell", "bilinear", "shufflebilinear")
            for lift in lifts if selector in ("uniform","random","fixedrandom") else ("selected",):
                for cached in (False, True) if selector in ("uniform", "fixedrandom") else (False,):
                    ops = {
                        i: (partial(prepare_one if cached else prepare_pair, local, global_),
                            partial(finish_one if cached else finish_pair, global_))
                        for i, (local, global_) in blocks.items()
                    }
                    base = Differential([(5, 6)], "static", {})
                    network_selector = "random" if cached and selector == "fixedrandom" else selector
                    v = SparseRecompute(stream, base, ops, network_selector, budget, 0, 1.0, False, lift, cached)
                    v.history = ref
                    v.begin(5, a); v.finish(5, mid)
                    v.begin(6, mid); v.finish(6, target)
                    for x in (a, query):
                        z = x
                        for i in (5, 6):
                            z = v.predict(i, z)
                        ids = v.patches
                        assert ids.unique().numel() == len(cells)
                        assert torch.equal(torch.isin(cells, ids-5).sum(1), torch.ones(len(cells), dtype=torch.int64))
                        assert torch.isfinite(z).all()
                        base_value = base.predict(5, x)
                        assert torch.equal(z[:, :, :5], base_value[:, :, :5])
                        if x is a:
                            assert torch.allclose(z, target, atol=3.e-6)
                            initial_ids = ids.clone()
                        else:
                            if selector == "fixedrandom":
                                assert torch.equal(ids, initial_ids)
                            if lift == "selected":
                                mask = torch.ones(n+5, dtype=torch.bool); mask[ids] = False
                                assert torch.equal(z[:, :, mask], base_value[:, :, mask])
                            if lift == "global":
                                shift = z[0, 0, 5:] - base_value[0, 0, 5:]
                                assert (shift - shift[:1]).abs().max() < 1.e-6
                            if lift in ("cell","bilinear","shufflebilinear"):
                                raw = outputs[selector,budget,"selected"]
                                assert torch.allclose(z.index_select(2,ids),raw.index_select(2,ids),atol=2e-5,rtol=2e-5)
                            key = (selector, budget, lift)
                            if cached:
                                assert torch.allclose(outputs[key], z, atol=2.e-5, rtol=2.e-5)
                                assert v.stats["reference_layer_recomputes"] == len(ops)
                            else:
                                outputs[key] = z
                    if cached and selector == "fixedrandom":
                        stream._count += 1
                        z = query
                        for i in (5, 6):
                            z = v.predict(i, z)
                        assert not torch.equal(v.patches, initial_ids)
                        assert v.stats["reference_layer_recomputes"] == 2 * len(ops)
                    stats.append((budget, selector, lift, cached))
    # Apply exactly one sparse block-pair to either the first or second gap,
    # while the other gap must return precisely its unmodified shortcut.
    ref.kv.extend(ref.kv[:3])
    base = Differential([(5,6),(8,9)], "static", {})
    for active in (6,9):
        local, global_ = blocks[6]
        v = SparseRecompute(stream,base,{active:(partial(prepare_one,local,global_),
                            partial(finish_one,global_))},"uniform",8,0,1.,True,"bilinear",True)
        v.history = ref
        for i in (5,8):
            v.begin(i,a); v.finish(i,mid)
            v.begin(i+1,mid); v.finish(i+1,target)
        for i in (5,8):
            out = v.predict(i+1,v.predict(i,query))
            cheap = base.predict(i,query)
            if i+1 != active:
                assert torch.equal(out,cheap)
            else:
                assert not torch.equal(out,cheap)
                assert torch.equal(out[:,:,:5], cheap[:,:,:5])
        assert v.stats["sparse_layer_calls"] == v.stats["sparse_stage_calls"] == 1
        stats.append(("one sparse layer in stage",active))
    for seed in (0,1):
        arms = {s: SparseRecompute(stream,base,{},s,8,seed,1.,False) for s in ("streamfixed","streamfresh")}
        for arm in arms.values():
            arm.history = ref
        trace = {s:[] for s in arms}
        for frame in range(6):
            if frame in (0,3):
                stream._count+=1
            for s,arm in arms.items():
                arm.frame_index=frame
                arm.prepare_view()
                first=arm.select(query,5);second=arm.select(query,8)
                assert torch.equal(first,second)
                trace[s].append(first)
        fixed, fresh = trace.values()
        for i in range(6):
            assert torch.equal(fixed[i],fresh[i-i%3])
            assert torch.equal(fixed[i],fresh[i]) == (i%3==0)
        assert all(a.stats["stream_map_draws"]==6 for a in arms.values())
        stats.append(("same random budget across stages, frames and commit transitions",seed))
    report = dict(grid="512x288 RGB, 18x32 patch rows", tests=len(stats), all_pass=True,
                  checks=["one unique ray per spatial stratum", "special rows equal shortcut",
                          "selected-only preserves all other patch rows", "zero-change input recovers anchor",
                          "broadcast has one channel correction per image",
                          "cached fixed-grid reference agrees with paired recomputation at 2e-5 atol/rtol",
                          "no repeated cached reference execution between two read-only queries",
                          "cached random map and reference persist between reads and refresh on the next commit",
                          "cell, bilinear, shuffled bilinear match paired and cached evaluation",
                          "per-cell random interpolation restores actual measured rows exactly",
                          "streamfixed/fresh share one equal-cost draw across stages and agree on the first read after each commit",
                          "one-stage repair leaves the other cheap gap bit-identical, equal single-layer calls"],
                  scope="Synthetic CPU blocks, 64 channels, and dense reference attention; no FPS or model quality score")
    out = Path(__file__).resolve().parents[2] / "outputs/lingbot_spatial_recompute/sparse_cpu_check.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
