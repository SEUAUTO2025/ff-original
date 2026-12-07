"""Contemporary, paired full-output speed measurements for four stream policies.

Each trial replays the same historical keyframes into a fresh stream, then
times 128 consecutive preloaded RGB frames with the original Uniform320 key
schedule. Forward/reverse orders use one shared model. Historical archived FPS
is never loaded. GPU-process inspection occurs outside the timed interval;
endpoint sampling cannot establish that no short-lived competitor ran between
samples, so absence of observed PIDs is explicitly not an isolation guarantee.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import gc

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "baseline/lingbot-map-v2"))
import worker

METHODS = ("native", "b14", "b16", "hybrid")


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def own_pids():
    pids = {os.getpid()}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("NSpid:"):
                pids.update(map(int, line.split()[1:]))
    except (OSError, ValueError):
        pass
    return pids


def smi_rows(query, selector):
    result = subprocess.run(
        ["nvidia-smi", f"--query-{selector}={query}", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=15,
    )
    return [[field.strip() for field in row] for row in csv.reader(io.StringIO(result.stdout)) if row]


def identify_gpu():
    """Resolve the current logical CUDA device to an nvidia-smi UUID."""
    current = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(current)
    info = dict(logical_device=current, name=properties.name,
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), uuid=None)
    try:
        rows = smi_rows("index,uuid,name", "gpu")
        native_uuid = str(getattr(properties, "uuid", ""))
        normalize = lambda value: value.lower().removeprefix("gpu-")
        matching = [row for row in rows if native_uuid and normalize(row[1]) == normalize(native_uuid)]
        resolution = "torch_device_properties_uuid"
        if not matching:
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
            selected = visible[current].strip() if current < len(visible) else ""
            matching = [row for row in rows if selected and (row[0] == selected or row[1] == selected)]
            resolution = "cuda_visible_devices_to_nvidia_smi"
        if not matching and len(rows) == 1:
            matching, resolution = rows, "single_physical_gpu"
        if len(matching) != 1:
            raise ValueError("Cannot unambiguously map the current CUDA device to a physical GPU")
        row = matching[0]
        info.update(uuid=row[1], physical_index=int(row[0]), identification=resolution)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        info["identification_error"] = f"{type(exc).__name__}: {exc}"
    return info


def process_snapshot(gpu):
    """Read-only process monitoring; call before/after, never inside the timer."""
    snapshot = dict(time_utc=utc(), scope="GPU compute applications sampled at trial endpoint")
    try:
        if gpu["uuid"] is None:
            raise ValueError("Physical GPU UUID was not resolved")
        rows = smi_rows("gpu_uuid,pid,process_name,used_gpu_memory", "compute-apps")
        applications = []
        for uuid, pid, name, memory in rows:
            if uuid != gpu["uuid"]:
                continue
            applications.append(dict(pid=int(pid), name=name, used_memory_mib=memory))
        ours = own_pids()
        external = [entry for entry in applications if entry["pid"] not in ours]
        snapshot.update(ok=True, gpu_uuid=gpu["uuid"], own_pids=sorted(ours),
                        applications=applications, external=external)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        snapshot.update(ok=False, external=[], error=f"{type(exc).__name__}: {exc}")
    return snapshot


def contention(before, after):
    external = sorted({entry["pid"] for sample in (before, after) for entry in sample.get("external", [])})
    if external:
        return dict(status="shared", shared=True, observed_external_pids=external,
                    isolation_verified=False)
    if not before.get("ok") or not after.get("ok"):
        return dict(status="unverified", shared=None, observed_external_pids=[], isolation_verified=False)
    return dict(status="no_external_pid_observed", shared=False, observed_external_pids=[],
                isolation_verified=False,
                limitation="Endpoint samples can miss competitors between samples; not certified isolated FPS")


def timing_summary(seconds):
    values = np.asarray(seconds, dtype=np.float64)
    if not len(values):
        return dict(frames=0, seconds=0.0, mean_ms=None, p50_ms=None, p95_ms=None, fps=None)
    if not np.isfinite(values).all() or not (values > 0).all():
        raise ValueError("Nonfinite or nonpositive forward timing")
    return dict(frames=len(values), seconds=float(values.sum()), mean_ms=float(values.mean() * 1000),
                p50_ms=float(np.percentile(values, 50) * 1000),
                p95_ms=float(np.percentile(values, 95) * 1000), fps=float(len(values) / values.sum()))


def scene_plan(scene, frames, warmup_keys):
    from lingbot_map2.utils.load_fn import uniform_keyframe_ids
    manifest_path = worker.BASE / "data/kitti" / scene / "manifest.json"
    manifest = worker.read(manifest_path)
    if manifest["frames"] != len(manifest["images"]):
        raise ValueError("Manifest frame count mismatch")
    keys = uniform_keyframe_ids(manifest["frames"], prefix=8)
    if warmup_keys < 72 or warmup_keys >= len(keys):
        raise ValueError("Need >=72 historical keys to fill prefix+window, and later frames to measure")
    historical = keys[:warmup_keys]
    start = historical[-1] + 1
    measured = list(range(start, start + frames))
    if not measured or measured[-1] >= manifest["frames"]:
        raise ValueError("Measured interval extends beyond the scene")
    key_set = set(keys)
    return dict(scene=scene, manifest=str(manifest_path), manifest_sha256=sha(manifest_path),
                frame_list_sha256=manifest["frame_list_sha256"] if "frame_list_sha256" in manifest else None,
                source_frames=manifest["frames"], historical_key_ids=historical,
                measured_raw_ids=measured, measured_key_ids=[i for i in measured if i in key_set],
                persistent_raw_ids=keys, historical_keys=warmup_keys,
                first_measured_raw_id=start, frames=frames), manifest


def measure(model, tensors, plan, method, pair, direction, order_index, gpu):
    key_set = set(plan["persistent_raw_ids"])
    samples = []
    gc.collect()
    torch.cuda.synchronize()
    with torch.inference_mode(), model.create_stream(output_device="cuda") as stream:
        # Ordinary frames do not commit state; replaying just historical keys
        # reconstructs exactly the same method-specific persistent state.
        for frame_id in plan["historical_key_ids"]:
            prediction = stream.online(tensors[frame_id], persistent=True)
            del prediction
        torch.cuda.synchronize()
        if stream._count != plan["historical_keys"]:
            raise RuntimeError("Historical replay did not establish the requested committed state")
        if len(stream._paged.active) != 72:
            raise RuntimeError("The eight-prefix plus 64-window KV state is not full")
        before = process_snapshot(gpu)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for frame_id in plan["measured_raw_ids"]:
            is_key = frame_id in key_set
            frame = tensors[frame_id]
            # Each timer includes synchronized online forward and complete heads,
            # but excludes I/O, preloading, history replay, telemetry and export.
            torch.cuda.synchronize()
            started = time.perf_counter()
            prediction = stream.online(frame, persistent=is_key)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            if prediction is None or prediction["depth"].numel() != 288 * 512 or prediction["depth_conf"].numel() != 288 * 512:
                raise RuntimeError("Every measured arrival must produce complete native-resolution geometry")
            if prediction["poses_c2w"].numel() != 16 or prediction["intrinsics"].numel() != 9:
                raise RuntimeError("Every measured arrival must produce pose and intrinsics")
            samples.append(dict(raw_id=frame_id, role="key" if is_key else "ordinary", seconds=elapsed))
            del prediction
        peak = torch.cuda.max_memory_allocated()
        after = process_snapshot(gpu)
        expected_count = plan["historical_keys"] + len(plan["measured_key_ids"])
        if stream._count != expected_count:
            raise RuntimeError("Measured replay committed a different keyframe schedule")
        stream_stats = deepcopy(getattr(stream, "tracking_stats", {}))
    torch.cuda.synchronize()
    row = dict(scene=plan["scene"], method=method, pair=pair, direction=direction, order_index=order_index,
               completed_utc=utc(), total=timing_summary([sample["seconds"] for sample in samples]),
               by_role={role: timing_summary([sample["seconds"] for sample in samples if sample["role"] == role])
                        for role in ("key", "ordinary")},
               contention=contention(before, after), monitoring_before=before, monitoring_after=after,
               peak_allocated_gib=peak / 2 ** 30, samples=samples, stream_stats=stream_stats,
               state_before_measurement=dict(committed=plan["historical_keys"], active_patch_keyframes=72))
    return row


def aggregate(trials):
    # Keep shared, unverified, and endpoint-clean trials in separate groups.
    grouped = defaultdict(list)
    for trial in trials:
        grouped[(trial["scene"], trial["method"], trial["contention"]["status"])].append(trial)
    result = []
    for (scene, method, status), entries in sorted(grouped.items()):
        all_samples = [sample for entry in entries for sample in entry["samples"]]
        result.append(dict(scene=scene, method=method, contention_status=status, trials=len(entries),
                           total=timing_summary([sample["seconds"] for sample in all_samples]),
                           by_role={role: timing_summary([sample["seconds"] for sample in all_samples if sample["role"] == role])
                                    for role in ("key", "ordinary")},
                           run_fps=[entry["total"]["fps"] for entry in entries],
                           directions=[entry["direction"] for entry in entries]))
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for JSON timing records")
    parser.add_argument("--scenes", nargs="+", choices=("02", "08"), default=["02", "08"])
    parser.add_argument("--frames", type=int, default=128)
    parser.add_argument("--warmup-keys", type=int, default=80)
    parser.add_argument("--pairs", type=int, default=1, help="Each pair contains a forward and reverse four-method pass")
    parser.add_argument("--plan-only", action="store_true", help="CPU protocol inspection, no model load or output writes")
    return parser.parse_args()


def main(args=None):
    args = parse_args() if args is None else args
    if args.frames < 1 or args.pairs < 1 or len(set(args.scenes)) != len(args.scenes):
        raise ValueError("Positive frames/pairs and unique scenes are required")
    plans_and_manifests = [scene_plan(scene, args.frames, args.warmup_keys) for scene in args.scenes]
    plans = [plan for plan, _ in plans_and_manifests]
    if args.plan_only:
        print(json.dumps(dict(plans=plans, orders=[list(METHODS), list(reversed(METHODS))], pairs=args.pairs), indent=2))
        return
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Choose a new output directory; speed trials are not silently resumed")
    args.output.mkdir(parents=True, exist_ok=True)
    model = worker.load()
    native_factory = model.create_stream
    native_metadata = deepcopy(model.metadata)
    gpu = identify_gpu()
    protocol = dict(schema_version=1, started_utc=utc(), gpu=gpu, methods=list(METHODS), pairs=args.pairs,
                    plans=plans, source_sha256={name: sha(HERE / name) for name in ("speed.py", "worker.py", "runtime.py")},
                    native_model_metadata=native_metadata,
                    timing="perf_counter around online plus trailing CUDA synchronize; GPU-preloaded images; full pose/intrinsics/depth/confidence; stream setup, reconstruction, image I/O, transfer, telemetry, export excluded",
                    history="Method-specific full state rebuilt by replaying every committed key before the fixed measured interval; noncommitting frames have no persistent effect",
                    ordering="Each pair: native,b14,b16,hybrid then hybrid,b16,b14,native; a fresh stream per trial",
                    monitoring="Same-GPU compute PID snapshots immediately before/after each measured interval; any observed competitor marks shared; failed monitoring marks unverified; endpoint-clean does not prove isolation",
                    archived_fps_used=False, aggregate="sum(frames)/sum(seconds), stratified by scene/method/observed contention; role means reported separately")
    save(args.output / "protocol.json", protocol)
    trials = []
    try:
        for plan, manifest in plans_and_manifests:
            ids = sorted(set(plan["historical_key_ids"] + plan["measured_raw_ids"]))
            with torch.inference_mode():
                tensors = {frame_id: model.prepare(manifest["images"][frame_id]).detach().to(model.device, copy=True)
                           for frame_id in ids}
            torch.cuda.synchronize()
            for pair in range(args.pairs):
                for direction, order in (("forward", METHODS), ("reverse", tuple(reversed(METHODS)))):
                    for order_index, method in enumerate(order):
                        if model._stream is not None:
                            raise RuntimeError("Previous trial did not close its stream")
                        if method == "native":
                            model.create_stream = native_factory
                            model.metadata = deepcopy(native_metadata)
                        else:
                            worker.install_method(model, method)
                        row = measure(model, tensors, plan, method, pair, direction, order_index, gpu)
                        trials.append(row)
                        trial_id = f"{plan['scene']}_pair{pair:02d}_{direction}_{order_index}_{method}"
                        save(args.output / "trials" / f"{trial_id}.json", row)
                        save(args.output / "summary.json", dict(status="running", trials=len(trials), groups=aggregate(trials)))
                        print(json.dumps({"trial": trial_id, "fps": row["total"]["fps"],
                                          "key_ms": row["by_role"]["key"]["mean_ms"],
                                          "ordinary_ms": row["by_role"]["ordinary"]["mean_ms"],
                                          "contention": row["contention"]["status"]}), flush=True)
            del tensors
            gc.collect()
            torch.cuda.synchronize()
        save(args.output / "summary.json", dict(status="complete", trials=len(trials),
                                                archived_fps_used=False, groups=aggregate(trials)))
    except Exception as exc:
        save(args.output / "summary.json", dict(status="failed", error=f"{type(exc).__name__}: {exc}",
                                                trials=len(trials), groups=aggregate(trials)))
        raise


if __name__ == "__main__":
    main()
