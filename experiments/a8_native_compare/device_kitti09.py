"""Measure the union of GPU compute kernel intervals, using the full-sequence inference harness."""
from pathlib import Path
import ctypes
import json
import os

import numpy as np

import full_kitti09 as benchmark

OUT = benchmark.ROOT / "outputs/a8_native_kitti09_device"
HOST = benchmark.OUT
REAL_RUN = benchmark.run
lib = ctypes.CDLL(str(OUT / "kernel_timer.so"))
lib.timestamp_ns.restype = ctypes.c_uint64
array_pointer = np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS")
lib.summarize.argtypes = [ctypes.c_size_t, *([array_pointer] * 5)]


class FrameClock:
    """The existing harness calls the timer exactly twice per frame around its synchronized inference."""

    def __init__(self):
        self.stamps = []

    def perf_counter(self):
        value = lib.timestamp_ns()
        self.stamps.append(value)
        return value * 1.e-9


def profile(model, frames, gt, commits, policy, rep):
    output = OUT / (policy + "_kernels.npz")
    if rep != 0 or output.exists():
        return
    lib.clear_trace()
    timer = FrameClock()
    benchmark.time = timer
    REAL_RUN(model, frames, gt, commits, policy, rep)
    assert len(timer.stamps) == len(frames) * 2
    bounds = np.array(timer.stamps, dtype=np.uint64).reshape(-1, 2)
    assert np.all(bounds[1:, 0] > bounds[:-1, 1])
    active, events, graph = np.zeros((3, len(frames)), np.uint64)
    status = lib.summarize(len(frames), bounds[:, 0].copy(), bounds[:, 1].copy(), active, events, graph)
    if status:
        raise RuntimeError(f"unusable CUDA kernel trace (error {status})")
    span = bounds[:, 1] - bounds[:, 0]
    assert np.all(events[7:] > 0) and np.all(active <= span)
    with np.load(benchmark.OUT / f"{policy}_r0.npz") as observed, np.load(HOST / f"{policy}_r0.npz") as control:
        np.testing.assert_array_equal(observed["actions"], control["actions"])
        np.testing.assert_array_equal(observed["poses"], control["poses"])
        actions = observed["actions"]
        # CUDAGraph nodes from the compiled backbone must be accounted for in the kernel trace.
        assert int(graph[64:].sum()) > 0, "missing CUDA Graph kernel records"
    np.savez_compressed(output, active_ns=active, wall_ns=span, kernel_count=events,
                        graph_kernel_count=graph, actions=actions)
    print("GPU_KERNEL_TRACE", policy, "steady device ms", active[64:].mean() / 1e6,
          "kernels", events.sum(), "graph kernels", graph.sum(), flush=True)


def check_graph_tracing():
    torch = benchmark.torch
    x = torch.ones(4096, device="cuda")
    y = x.clone()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y.add_(x)
    torch.cuda.synchronize()
    lib.clear_trace()
    a = np.asarray([lib.timestamp_ns()], dtype=np.uint64)
    graph.replay()
    torch.cuda.synchronize()
    b = np.asarray([lib.timestamp_ns()], dtype=np.uint64)
    active, count, graph_count = np.zeros((3, 1), np.uint64)
    assert lib.summarize(1, a, b, active, count, graph_count) == 0
    assert 0 < active[0] <= b[0] - a[0] and graph_count[0] >= 1, "no GPU graph kernels recorded"
    print("CUPTI_GRAPH_PROBE", active[0], count[0], graph_count[0], flush=True)


def main():
    if not (HOST / "done").exists():
        raise RuntimeError("Finish the primary unprofiled timing before device-only tracing.")
    benchmark.OUT = OUT / f"trace-{os.getpid()}"
    benchmark.OUT.mkdir(exist_ok=False)
    benchmark.run = profile
    benchmark.report = lambda: None
    lib.start_tracing()
    try:
        check_graph_tracing()
        benchmark.main()
    finally:
        lib.stop_tracing()
    rows = {}
    for name in ("native", "a8"):
        with np.load(OUT / (name + "_kernels.npz")) as data:
            rows[name] = {}
            for label, start in (("steady", 64), ("all", 0)):
                active = data["active_ns"][start:]
                rows[name][label] = dict(frames=len(active), kernel_ms_per_frame=float(active.mean()/1e6),
                                         kernel_records=int(data["kernel_count"][start:].sum()),
                                         cuda_graph_kernel_records=int(data["graph_kernel_count"][start:].sum()))
    for label in ("steady", "all"):
        rows[label + "_kernel_time_ratio"] = rows["native"][label]["kernel_ms_per_frame"] / rows["a8"][label]["kernel_ms_per_frame"]
    rows["scope"] = "Single exclusive-GPU CUPTI profiling pass per method; union of concurrent (incl. CUDA Graph) kernel execution intervals inside per-frame inference. CPU, transfers, and gaps excluded. Not achievable FPS."
    (OUT / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
