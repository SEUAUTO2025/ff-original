"""Measure native 512×288 LingBot single-frame linear shapes, without loading the model."""
import argparse
import json
import math
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# The encoder has CLS + four storage tokens, the aggregator has camera + four registers.
ROWS = 18 * 32 + 5
FP8 = torch.float8_e4m3fn
OPS = {"qkv": (1024, 3072), "proj": (1024, 1024), "fc1": (1024, 4096), "fc2": (4096, 1024)}
ROOT = Path(__file__).resolve().parents[2]


@triton.jit
def _amax_part(x, partial, n: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    v = tl.load(x+i, mask=i < n, other=0.).to(tl.float32)
    tl.store(partial+tl.program_id(0), tl.max(tl.abs(v), axis=0))


@triton.jit
def _reduce_scale(partial, scale, n: tl.constexpr, block: tl.constexpr):
    i = tl.arange(0, block)
    val = tl.max(tl.load(partial+i, mask=i < n, other=0.), axis=0)
    tl.store(scale, tl.maximum(val, 1.e-8) / 448.)


@triton.jit
def _quant_pad(x, q, scale, n: tl.constexpr, n_padded: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    value = tl.load(x+i, mask=i < n, other=0.).to(tl.float32) / tl.load(scale)
    tl.store(q+i, tl.minimum(tl.maximum(value, -448.), 448.), mask=i < n_padded)


def activation_scale(x, partial, scale):
    _amax_part[(partial.numel(),)](x, partial, x.numel(), 1024)
    _reduce_scale[(1,)](partial, scale, partial.numel(), triton.next_power_of_2(partial.numel()))


def quant_pad(x, q, scale):
    _quant_pad[(triton.cdiv(q.numel(), 512),)](x, q, scale, x.numel(), q.numel(), 512)
    return q


def weight_pool(k, n, mib):
    # For each linear shape, cycle through more weights than GPU L2 holds.
    count = max(1, math.ceil(mib * 2**20 / (k*n)))
    pool = []
    for _ in range(count):
        w = torch.empty((n, k), device="cuda", dtype=torch.bfloat16).normal_(std=1/math.sqrt(k))
        b = torch.empty(n, device="cuda", dtype=torch.bfloat16).normal_(std=0.02)
        scale = (w.abs().amax().float().clamp_min(1.e-8) / 448.).reshape(1)
        wq = (w.float()/scale).clamp(-448., 448.).to(FP8)
        pool.append((w, b, wq.T, scale))
    return pool


def accuracy(y, ref):
    diff = (y.float() - ref.float()).flatten()
    reference = ref.float().flatten()
    return {"relative_l2": (diff.norm()/reference.norm()).item(),
            "cosine": F.cosine_similarity(y.float().flatten(), reference, dim=0).item(),
            "max_abs": diff.abs().amax().item()}


def measure_all(functions, pool, args, graphed):
    names = list(functions)
    for step in range(args.warmup):
        for name in names:
            functions[name](pool[step % len(pool)])
    torch.cuda.synchronize()
    events = {name: [] for name in names}
    iterations = max(len(pool), args.iters)
    graphs = {}
    if graphed:
        for name in names:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for i in range(iterations):
                    functions[name](pool[i % len(pool)])
            graphs[name] = graph
            graph.replay()
        torch.cuda.synchronize()
    for rep in range(args.repeats):
        # Rotate order across repeats to dilute clock / order effects.
        for name in names[rep % len(names):] + names[:rep % len(names)]:
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record()
            if graphed:
                graphs[name].replay()
            else:
                for i in range(iterations):
                    functions[name](pool[(i+rep) % len(pool)])
            end.record()
            events[name].append((begin, end))
    torch.cuda.synchronize()
    runs = {name: [a.elapsed_time(b)*1000/iterations for a, b in pairs] for name, pairs in events.items()}
    return {name: {"median_us": statistics.median(times), "repeat_us": times} for name, times in runs.items()}


def one_shape(k, n, args):
    rows_padded = triton.cdiv(ROWS, 16) * 16
    x = torch.randn(ROWS, k, device="cuda", dtype=torch.bfloat16)
    calibration = torch.randn_like(x)
    static_scale = (calibration.abs().amax().float().clamp_min(1.e-8) / 448.).reshape(1)
    del calibration
    quantized = torch.empty((rows_padded, k), device="cuda", dtype=FP8)
    partial = torch.empty(triton.cdiv(x.numel(), 1024), device="cuda")
    dynamic_scale = torch.empty(1, device="cuda")
    activation_scale(x, partial, dynamic_scale)
    q_pre = quant_pad(x, quantized, dynamic_scale).clone()
    pool = weight_pool(k, n, args.pool_mib)
    def mm(q, scale, w):
        return torch._scaled_mm(q, w[2], scale_a=scale, scale_b=w[3], bias=w[1],
                                out_dtype=torch.bfloat16, use_fast_accum=False)[:ROWS]
    def dynamic(w):
        activation_scale(x, partial, dynamic_scale)
        return mm(quant_pad(x, quantized, dynamic_scale), dynamic_scale, w)
    functions = {
        "bf16": lambda w: F.linear(x, w[0], w[1]),
        "fp8_prequantized": lambda w: mm(q_pre, dynamic_scale, w),
        "fp8_static": lambda w: mm(quant_pad(x, quantized, static_scale), static_scale, w),
        "fp8_dynamic": dynamic,
    }
    initial = pool[0]
    ref = functions["bf16"](initial)
    errors = {name: accuracy(fn(initial), ref) for name, fn in functions.items()}
    row = {"m": ROWS, "m_padded_fp8": rows_padded, "k": k, "n": n,
            "weight_count": len(pool), "fp8_weight_pool_mib": len(pool)*k*n/2**20,
            "accuracy": errors}
    for field, graphed in [("timing", False), ("graph_timing", True)]:
        if graphed and args.no_graph:
            continue
        times = measure_all(functions, pool, args, graphed)
        for info in times.values():
            info["speedup_vs_bf16"] = times["bf16"]["median_us"]/info["median_us"]
        row[field] = times
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"outputs/lingbot_native_speed/fp8_gemm.json")
    parser.add_argument("--pool-mib", type=int, default=160, help="Minimum cyclic FP8 weights per shape")
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--iters", type=int, default=64, help="Timed iterations per repeat, at least one pool traversal")
    parser.add_argument("--no-graph", action="store_true", help="Skip separate launch-overhead-free CUDA graph measurement")
    args = parser.parse_args()
    if min(args.warmup, args.repeats, args.iters, args.pool_mib) < 1:
        parser.error("all timing and pool parameters must be positive")
    torch.manual_seed(42)
    props = torch.cuda.get_device_properties(0)
    result = {"gpu": props.name, "compute_capability": [props.major, props.minor],
              "torch": torch.__version__, "cuda": torch.version.cuda, "triton": triton.__version__,
              "settings": {k:v for k,v in vars(args).items() if k != "out"},
              "inputs": "Synthetic BF16 weights, inputs and independent static calibration. All cases return 581 rows with bias.",
              "notes": "Standalone linears with eager launches and, by default, CUDA graph replay; preallocated quantization buffers. No model loading, head, attention, or stream latency.",
              "ops": {}}
    args.out.parent.mkdir(exist_ok=True, parents=True)
    def save():
        tmp = args.out.with_suffix(args.out.suffix+".tmp")
        tmp.write_text(json.dumps(result, indent=2)+"\n")
        tmp.replace(args.out)
    with torch.inference_mode():
        for name, (k, n) in OPS.items():
            try:
                result["ops"][name] = one_shape(k, n, args)
            except Exception as exc:
                result["ops"][name] = {"error": f"{type(exc).__name__}: {exc}"}
                save()
                raise
            save()
            print(name, {key: round(t["median_us"], 1) for key,t in result["ops"][name]["timing"].items()}, flush=True)
    for field in ("timing", "graph_timing"):
        if field not in result["ops"]["qkv"]:
            continue
        keys = result["ops"]["qkv"][field].keys()
        totals = {key: sum(o[field][key]["median_us"] for o in result["ops"].values()) for key in keys}
        result[field+"_sum_of_four_medians_us"] = totals
        result[field+"_linear_only_speedup"] = {key: totals["bf16"]/elapsed for key, elapsed in totals.items()}
    save()
    print(args.out, result["timing_linear_only_speedup"], flush=True)


if __name__ == "__main__":
    main()
