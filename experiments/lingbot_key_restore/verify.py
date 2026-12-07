"""Check real-image key restoration and read rollback using one GPU model.

This is a short functional check, not a speed or trajectory-quality benchmark.
All lanes receive identical preprocessed images and the same persistent IDs.
No GPU work occurs with --plan-only. The caller owns GPU scheduling.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "baseline/lingbot-map-v2"))
sys.path.insert(0, str(ROOT / "evaluation/lingbot2_pruning_kitti"))
import runtime as hybrid_runtime
from variant import install as install_variant
from lingbot_map2.utils.load_fn import uniform_keyframe_ids

MANIFEST_ROOT = ROOT / "evaluation/lingbot2_vs_abot_20261130/data/kitti"
FIELDS = ("pose_enc", "poses_c2w", "intrinsics", "depth", "depth_conf", "frame_indices")


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def tensor_bytes(tensor):
    return tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()


def camera_copy(camera):
    if camera is None:
        return {}
    return {f"{iteration}/{name}": value.detach().cpu().clone()
            for iteration, bank in enumerate(camera) for name, value in sorted(bank.items())}


def camera_digest(camera):
    digest = hashlib.sha256()
    if camera is None:
        return None
    for iteration, bank in enumerate(camera):
        for name, value in sorted(bank.items()):
            digest.update(f"{iteration}/{name}/{tuple(value.shape)}/{value.dtype}".encode())
            digest.update(tensor_bytes(value))
    return digest.hexdigest()


def state_snapshot(stream):
    pool = stream._paged
    return dict(
        count=stream._count, frame_count=stream.frame_count,
        pending_images=len(stream._pending), camera_sha256=camera_digest(stream._camera),
        cache_index=sorted(stream.cache_index.items()),
        paged=None if pool is None else dict(
            count=pool.count, layers=pool.layers, active=list(pool.active), free=list(pool.free),
            pending=pool.pending is not None,
        ),
    )


class MapAudit(dict):
    """Observe the actual skipped-stage lookup without changing tensor arithmetic."""
    def __init__(self, values):
        super().__init__(values)
        self.stage12_gets = 0

    def get(self, key, default=None):
        if key == 12:
            self.stage12_gets += 1
        return super().get(key, default)


def comparison(actual, reference, atol, rtol):
    if set(actual) != set(reference):
        raise AssertionError("Compared outputs/camera states have different fields")
    result = {}
    for key in sorted(actual):
        value, expected = actual[key], reference[key]
        if value.shape != expected.shape or value.dtype != expected.dtype:
            raise AssertionError(f"Shape/dtype mismatch at {key}")
        equal = torch.equal(value, expected)
        difference = value.double() - expected.double()
        result[key] = dict(
            exact=equal, close=bool(torch.allclose(value, expected, atol=atol, rtol=rtol)),
            max_abs=float(difference.abs().max()) if difference.numel() else 0.0,
            rmse=float(difference.square().mean().sqrt()) if difference.numel() else 0.0,
        )
    return dict(exact=all(v["exact"] for v in result.values()),
                close=all(v["close"] for v in result.values()), fields=result)


def compact_camera_comparison(actual, reference, atol, rtol):
    values = comparison(actual, reference, atol, rtol)
    return dict(exact=values["exact"], close=values["close"], tensors=len(values["fields"]),
                max_abs=max((v["max_abs"] for v in values["fields"].values()), default=0.0))


def output_copy(result, expected_frames):
    missing = set(FIELDS) - set(result)
    if missing:
        raise AssertionError(f"Missing native output fields: {missing}")
    output = {}
    for name in FIELDS:
        tensor = torch.as_tensor(result[name]).detach().cpu().clone()
        if len(tensor) != expected_frames or not torch.isfinite(tensor).all():
            raise AssertionError(f"Nonfinite/incomplete {name} output")
        output[name] = tensor
    if output["poses_c2w"].shape[-2:] != (4, 4) or output["intrinsics"].shape[-2:] != (3, 3):
        raise AssertionError("Incomplete camera matrix output")
    return output


def make_plan(args):
    hybrid_runtime.checked_specs()
    if len(args.sequences) != len(set(args.sequences)):
        raise ValueError("Choose each sequence once")
    cases = []
    for scene in args.sequences:
        manifest_path = MANIFEST_ROOT / scene / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        paths = manifest["images"][:args.frames]
        if len(paths) != args.frames or any(not Path(path).is_file() for path in paths):
            raise ValueError(f"Missing requested cached KITTI images for {scene}")
        keys = [index for index in uniform_keyframe_ids(manifest["frames"], prefix=8,
                                                       interval=args.interval) if index < args.frames]
        after_prefix = [index for index in keys if index >= 8]
        if len(after_prefix) < 2:
            raise ValueError("Need at least two post-prefix commits; increase --frames or set --interval")
        if not any(second - first >= 3 for first, second in zip(after_prefix, after_prefix[1:])):
            raise ValueError("Need at least two consecutive ordinary reads between post-prefix commits")
        cases.append(dict(scene=scene, manifest=str(manifest_path), source_frames=manifest["frames"],
                          paths=paths, persistent_raw_ids=keys))
    return dict(
        scope="Short real-image functional verification; no acceleration/ATE claim",
        compile=args.compile, input_wh=[512, 288], depth_chunk_size=1, frames=args.frames, cases=cases,
        schedule="Official Uniform320 on full sequence length" if args.interval is None
                 else f"Explicit verification interval {args.interval}",
        lanes=["b14", "hybrid", "b16", "b14_key_only"], atol=args.atol, rtol=args.rtol,
        maps_sha256=list(hybrid_runtime.EXPECTED_MAP_HASHES),
        runtime_sha256=hybrid_runtime.sha(Path(hybrid_runtime.__file__)),
        verify_sha256=hybrid_runtime.sha(Path(__file__)),
        state_audit="Count, active/free page metadata, pending transaction and all camera cache values; "
                    "next-key equality checks functional preservation of committed KV state",
    )


def run_lane(model, lane, frames, keys, args, baseline=None, hybrid=None):
    if lane == "hybrid":
        hybrid_runtime.install(model)
    else:
        install_variant(model, hybrid_runtime.B16_SPEC if lane == "b16" else hybrid_runtime.B14_SPEC)
    audited_maps = MapAudit(model.pruning_maps)
    model.pruning_maps = audited_maps
    calls = []

    def stage12_hook(module, inputs):
        calls.append(int(inputs[0].shape[0]))

    hook = model._native.aggregator.frame_blocks[12].register_forward_pre_hook(stage12_hook)
    stream = model.create_stream(output_device="cuda", depth_chunk_size=1)
    outputs, camera_states, rows = {}, {}, []
    commits = 0
    try:
        for raw_id, frame in enumerate(frames):
            persistent = raw_id in keys
            if lane == "b14_key_only" and not persistent:
                continue
            before = state_snapshot(stream)
            call_start, gets_start = len(calls), audited_maps.stage12_gets
            result = stream.online(frame.to(model.device), persistent=persistent)
            after = state_snapshot(stream)
            commits += int(persistent)
            if after["frame_count"] != commits or after["count"] != (commits if commits >= 8 else 0):
                raise AssertionError(f"{lane} raw {raw_id}: committed clock changed incorrectly")
            if after["paged"] is not None:
                if after["paged"]["pending"] or after["paged"]["count"] != commits:
                    raise AssertionError(f"{lane} raw {raw_id}: uncommitted/paged clock mismatch")
                expected_layers = 16 if lane == "b16" else 17
                if after["paged"]["layers"] != expected_layers:
                    raise AssertionError(f"{lane}: incorrect physical cache layout")
            if not persistent and before != after:
                raise AssertionError(f"{lane} raw {raw_id}: read did not roll back committed state")
            invocation_frames = calls[call_start:]
            map_gets = audited_maps.stage12_gets - gets_start
            computed = result is not None
            should_skip = lane == "b16" or (lane == "hybrid" and not persistent)
            expected_invocations = int(computed and not should_skip)
            if len(invocation_frames) != expected_invocations or map_gets != int(computed and should_skip):
                raise AssertionError(f"{lane} raw {raw_id}: stage-12 branch/map invocation mismatch")
            row = dict(raw_id=raw_id, persistent=persistent, emitted=computed,
                       count=after["count"], frame_count=after["frame_count"],
                       stage12_invocation_frames=invocation_frames, stage12_map_gets=map_gets,
                       read_rollback_exact=(before == after) if not persistent else None)
            if computed:
                expected_frames = 8 if raw_id == 7 else 1
                output = output_copy(result, expected_frames)
                if invocation_frames and invocation_frames != [expected_frames]:
                    raise AssertionError("Stage-12 did not process every expected key/prefix frame")
                row["output_shapes"] = {name: list(value.shape) for name, value in output.items()}
                if lane in ("b14", "hybrid"):
                    outputs[raw_id] = output
                camera = camera_copy(stream._camera) if persistent else None
                if lane == "b14" and persistent:
                    camera_states[raw_id] = camera
                if baseline is not None:
                    row["vs_b14"] = comparison(output, baseline["outputs"][raw_id], args.atol, args.rtol)
                    if persistent and lane in ("hybrid", "b14_key_only"):
                        row["camera_vs_b14"] = compact_camera_comparison(
                            camera, baseline["cameras"][raw_id], args.atol, args.rtol)
                        if not row["vs_b14"]["close"] or not row["camera_vs_b14"]["close"]:
                            raise AssertionError(f"{lane} raw {raw_id}: restored key differs from B14")
                if hybrid is not None:
                    row["vs_hybrid"] = comparison(output, hybrid["outputs"][raw_id], args.atol, args.rtol)
                del output, result, camera
            elif raw_id >= 7:
                raise AssertionError(f"{lane} omitted an initialized output")
            rows.append(row)
        stats = dict(getattr(stream, "tracking_stats", {}))
        if lane == "hybrid":
            expected = dict(key_arrivals=len(keys), read_arrivals=len(frames)-len(keys),
                            key_stage12_invocations=1+sum(index >= 8 for index in keys),
                            key_stage12_frames=len(keys), ordinary_stage12_skips=len(frames)-len(keys))
            if any(stats.get(key) != value for key, value in expected.items()):
                raise AssertionError(f"Hybrid tracking counters disagree with observed execution: {stats}")
        summary = dict(lane=lane, frames_submitted=len(rows), persistent_arrivals=commits,
                       full_outputs=sum(8 if row["raw_id"] == 7 else 1 for row in rows if row["emitted"]),
                       stage12_block_invocations=len(calls), stage12_frames=sum(calls),
                       stage12_map_gets=audited_maps.stage12_gets, tracking_stats=stats,
                       final_state=state_snapshot(stream), rows=rows)
        print(json.dumps(dict(lane=lane, status="passed", frames_submitted=len(rows),
                              stage12_block_invocations=len(calls), stage12_map_gets=audited_maps.stage12_gets)), flush=True)
        return dict(summary=summary, outputs=outputs, cameras=camera_states)
    finally:
        hook.remove()
        stream.close()
        if model._stream is not None:
            raise AssertionError("Stream close failed to release ownership")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequences", nargs="+", choices=["02", "08"], default=["02", "08"])
    parser.add_argument("--frames", type=int, default=26)
    parser.add_argument("--interval", type=int, help="Optional verification override; default is full-sequence Uniform320")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--rtol", type=float, default=0.0)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/lingbot_key_restore/verification.json")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.frames < 10 or args.atol < 0 or args.rtol < 0 or (args.interval is not None and args.interval < 1):
        parser.error("frames >= 10, finite nonnegative tolerances and a positive interval are required")
    if not torch.isfinite(torch.tensor([args.atol, args.rtol])).all():
        parser.error("Tolerances must be finite")
    plan = make_plan(args)
    if args.plan_only:
        print(json.dumps(plan, indent=2))
        return
    report = dict(status="running", plan=plan, scenes=[], started_unix=time.time())
    save(args.output, report)
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("GPU verification requires CUDA; use --plan-only for a CPU preflight")
        torch.set_num_threads(4)
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        from lingbot_map2 import load_model
        weights = ROOT / "weight/lingbot-map-v2-base-streaming"
        model = load_model(weights / "model_weights.pt", config=weights / "config.json",
                           device="cuda", compile=args.compile, depth=True)
        report["checkpoint_sha256"] = model.metadata["checkpoint_sha256"]
        with torch.inference_mode():
            for case in plan["cases"]:
                # CPU copies are shared by all lanes. Only one stream/cache is resident.
                frames = [model.prepare(path) for path in case["paths"]]
                digest = hashlib.sha256()
                for frame in frames:
                    digest.update(tensor_bytes(frame))
                keys = set(case["persistent_raw_ids"])
                baseline = run_lane(model, "b14", frames, keys, args)
                hybrid = run_lane(model, "hybrid", frames, keys, args, baseline=baseline)
                b16 = run_lane(model, "b16", frames, keys, args, baseline=baseline, hybrid=hybrid)
                key_only = run_lane(model, "b14_key_only", frames, keys, args, baseline=baseline)
                report["scenes"].append(dict(scene=case["scene"], status="passed",
                    preprocessed_sha256=digest.hexdigest(),
                    lanes=[value["summary"] for value in (baseline, hybrid, b16, key_only)]))
                save(args.output, report)
                del baseline, hybrid, b16, key_only, frames
                gc.collect()
        report.update(status="passed", finished_unix=time.time())
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}",
                      traceback=traceback.format_exc(), finished_unix=time.time())
        save(args.output, report)
        raise
    save(args.output, report)
    print(json.dumps(dict(status=report["status"], output=str(args.output),
                          scenes=[scene["scene"] for scene in report["scenes"]])), flush=True)


if __name__ == "__main__":
    main()
