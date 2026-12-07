"""Frame-synchronous ABot evaluation with either native or deployed neural forwards."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/surface_budget"))
sys.path.insert(0, str(ROOT / "evaluation/lingbot2_vs_abot_20261130"))
from abot_exp import Policy, cpu, save
from abot_recon.config import InferenceConfig
from abot_recon.model import ReleasedABotReconModel
from abot_recon.preprocessing import preprocess_image
from infer import dump, sample_local


class DenseOutput:
    """Retain the unchanged native pointmap on sampled refresh frames for export."""

    def __init__(self, model):
        self.enabled = False
        self.local = None
        native_forward = model._forward_frame_paged

        def forward(*args, **kwargs):
            result = native_forward(*args, **kwargs)
            if self.enabled:
                self.local = result["local_points"].detach().reshape(280, 504, 3)
            return result

        model._forward_frame_paged = forward

    def export(self, out, frame_id, pose, z, confidence, k):
        if self.local is None:
            z = cpu(z)
            k = cpu(k)
            y, x = np.indices(z.shape, dtype=np.float32)
            local = np.stack(((x - k[0, 2]) * z / k[0, 0],
                              (y - k[1, 2]) * z / k[1, 1], z), axis=-1)
        else:
            local = cpu(self.local)
        points, conf, x, y = sample_local(local, cpu(confidence), "abot")
        supported = (conf > 0) & np.isfinite(points).all(1) & (points[:, 2] > 0)
        save(out / "dense" / f"{frame_id:06}.npz", frame=frame_id, pose=pose,
             x=x, y=y, local_points=points, confidence=conf, supported=supported)
        self.local = None


@torch.inference_mode()
def run(manifest, out, limit, backend="native", policy_name="key4"):
    m = json.loads(manifest.read_text())
    paths = m["images"][:limit or None]
    n = len(paths)
    if n < 8 or len(m["images"]) != m["frames"] or m["frames"] > 22000:
        raise ValueError(f"Invalid frame count for {manifest}")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "inference.json").exists():
        raise FileExistsError(f"Completed sequence already exists: {out}")
    dense = m["dataset"] == "7scenes"
    if dense:
        (out / "dense").mkdir(exist_ok=True)

    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    graph = None
    if backend == "deploy16":
        sys.path.insert(0, str(ROOT / "acc-research/experiments/abot_b16_speed"))
        from deploy import load
        model, storage = load()
        _, graph = model._speed_installation
        removed = storage["removed_blocks"]
        if len(removed) != 16 or not graph.enabled:
            raise RuntimeError("The requested B16 deployment was not installed")
    else:
        config = InferenceConfig(
            checkpoint=ROOT / "ABot-Acceleration/weights/base/abot_recon.safetensors",
            attention_backend="paged", output_points=True, output_confidence=True,
            loop_closure=False, max_frames=22000,
        )
        model = ReleasedABotReconModel(config).network.eval()
        model._ensure_paged_manager(H=280, W=504, dtype=torch.bfloat16, device=device)
        removed = []
    if policy_name == "key4":
        policy = Policy(model, model._paged_manager, None)
    else:
        policy = None
        model._paged_manager.reset()
    ref = state = None
    native_forwards = 0
    dense_output = DenseOutput(model) if dense else None
    poses = np.empty((n, 4, 4), dtype=np.float32)
    seconds = np.empty(n, dtype=np.float64)
    scheduled = np.zeros(n, dtype=bool)
    tracked = np.zeros(n, dtype=bool)
    anchor_ids = np.empty(n, dtype=np.int32)
    last_anchor = -1
    measured_end = min(n, 512)
    allocated = np.empty(n, dtype=np.int64)
    reserved = np.empty(n, dtype=np.int64)
    wall = time.perf_counter()

    for j, path in enumerate(paths):
        with Image.open(path) as image:
            frame = preprocess_image(image)[0][None, None].to(device, dtype=torch.bfloat16)
        if dense:
            dense_output.enabled = j % 5 == 0
        scheduled[j] = policy is None or j < 8 or (j - 7) % 4 == 0
        anchor_ids[j] = last_anchor
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if policy is None:
                pred = model._forward_frame_paged(frame, frame_idx=j, ref_hidden=ref, camera_state=state)
                ref, state = pred.get("ref_hidden"), pred["camera_state"]
                pose = pred["camera_poses"].reshape(4, 4)
                ok = False
                native_forwards += 1
            else:
                pose, z, conf, k, ok, roi, fill, memory = policy.one(frame, "key4", j)
                native_forwards = policy.jj
        torch.cuda.synchronize()
        seconds[j] = time.perf_counter() - start
        allocated[j] = torch.cuda.max_memory_allocated()
        reserved[j] = torch.cuda.max_memory_reserved()
        tracked[j] = ok
        if not ok:
            last_anchor = j
        poses[j] = cpu(pose)
        if not np.isfinite(poses[j]).all():
            raise ValueError(f"Invalid pose at frame {j} in {manifest}")
        if dense and dense_output.enabled:
            if policy is None:
                z = k = None  # DenseOutput retained this native pointmap.
                conf = torch.sigmoid(pred["conf"].reshape(280, 504).float())
            dense_output.export(out, j, poses[j], z, conf, k)
        if policy is None:
            del pred
            if dense and dense_output.enabled:
                del conf
        else:
            del z, conf, k, roi, fill, memory
        if (j + 1) % 100 == 0 or j == 0 or j + 1 == n:
            dump(out / "progress.json", dict(status="running", frame=j + 1, total=n,
                 matched=int(tracked[:j + 1].sum()), native_forwards=native_forwards))
            print(f'{m["dataset"]}/{m["scene"]} {j+1}/{n} native={native_forwards}', flush=True)
        del frame, pose

    fallback = ~scheduled & ~tracked
    if (scheduled & tracked).any() or int((~tracked).sum()) != native_forwards:
        raise ValueError("Inconsistent Key4 route trace")
    graph_captured = graph is not None and graph.graph is not None
    if graph is not None and native_forwards > graph.start and not graph_captured:
        raise RuntimeError("B16 full-frame CUDA graph was not captured")
    save(out / "routing.npz", scheduled=scheduled, tracked=tracked, fallback=fallback,
         anchor_ids=anchor_ids)
    np.save(out / "poses_raw.npy", poses)
    np.save(out / "forward_seconds.npy", seconds)
    if measured_end > 64:
        for filename, end in (("efficiency.json", measured_end), ("efficiency_full.json", n)):
            t = seconds[64:end]
            dump(out / filename, dict(
                frames=len(t), warmup_frames=64, input_frames=end, fps=len(t) / t.sum(),
                latency_p50_ms=1000 * np.median(t), latency_p90_ms=1000 * np.quantile(t, .9),
                latency_p95_ms=1000 * np.quantile(t, .95),
                peak_allocated_gib=float(allocated[64:end].max()) / 2**30,
                peak_reserved_gib=float(reserved[64:end].max()) / 2**30,
                full_sequence_fps_after_warmup=(n-64) / seconds[64:].sum(),
                full_sequence_peak_allocated_gib=float(allocated.max()) / 2**30,
                full_sequence_peak_reserved_gib=float(reserved.max()) / 2**30,
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                timing=("Synchronized from GPU-resident input through policy outputs, including CPU matching, PnP, transfers needed by the policy, splat and fallbacks; excludes file IO, input upload, output export."
                        if policy is not None else "Synchronized from GPU-resident input through the complete neural forward, including camera, point and confidence heads and recurrent state; excludes file IO, input upload, output export."),
                source_sequence_frames=m["frames"]))
    strategy = policy_name if graph is None else ("b16_deploy_key4" if policy is not None else "b16_deploy")
    dump(out / "inference.json", dict(
        status="complete", model="abot", strategy=strategy, backend=backend, policy=policy_name,
        dataset=m["dataset"], scene=m["scene"],
        frames=n, source_frames=m["frames"], partial=n != m["frames"], speed_only=False,
        frame_list_sha256=m["frame_list_sha256"], run_wall_seconds=time.perf_counter() - wall,
        python=sys.executable, scheduled=int(scheduled.sum()), fallback=int(fallback.sum()),
        matched=int(tracked.sum()), native_forwards=native_forwards, native=dict(
            input_wh=[504, 280], window=12, retained_blocks=len(model.decoder) - len(removed),
            removed_blocks=removed, deployment="b16_c05_typed" if graph else "original",
            cuda_graph_captured=graph_captured, graph_capture_seconds=graph.capture_seconds if graph else 0,
            graph_first_raw_frame=int(np.flatnonzero(~tracked)[graph.start]) if graph_captured else None,
            graph_replays=native_forwards - graph.start if graph_captured else 0,
            loop_closure=False, max_frames=model.paged_max_total_frames, attention="FlashInfer paged",
            rope2d_backend=os.getenv("ABOT_RECON_ROPE2D_BACKEND"),
            schedule="First 8 native, then (frame_id - 7) % 4 == 0 native. The schedule keeps its raw-frame phase after a fallback." if policy else "Native every frame.",
            matching="LK and PnP with the most recent native key or fallback; accept only when PnP passes its inlier checks and forward-splat coverage is >=0.8. A successful match leaves both anchor and native cache untouched." if policy else None,
            fallback="Failed PnP or low coverage runs this backend immediately, appends a native cache entry and replaces the anchor; native frame_idx increments only for scheduled and fallback forwards." if policy else None,
            dense="Native local pointmap on neural frames. On matched frames, backproject Key4 splat depth using its anchor intrinsics. supported marks measured positive-confidence pixels.")))
    dump(out / "progress.json", dict(status="complete", frame=n, total=n, native_forwards=native_forwards,
         matched=int(tracked.sum()), fallback=int(fallback.sum())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--backend", choices=["native", "deploy16"], default="native")
    ap.add_argument("--policy", choices=["key4", "full"], default="key4")
    a = ap.parse_args()
    if a.limit < 0:
        ap.error("--limit must be nonnegative")
    run(a.manifest, a.output, a.limit, a.backend, a.policy)
