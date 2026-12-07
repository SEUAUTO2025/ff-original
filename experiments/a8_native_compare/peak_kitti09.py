"""Peak allocated CUDA memory while processing KITTI 09 one frame at a time."""
import gc
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from full_kitti09 import DATA, ROOT, Regional, Stream, Tracker, gpu_only, load_model, uniform_keyframe_ids


OUT = ROOT / "outputs/a8_native_kitti09_memory"
GIB = 1024 ** 3


def memory_summary(records, start, stop):
    selected = records[start:stop]
    frame = max(selected, key=lambda r: r["peak_allocated"])
    return {
        "frames": len(selected),
        "peak_allocated_gib": frame["peak_allocated"] / GIB,
        "peak_allocated_bytes": frame["peak_allocated"],
        "peak_reserved_gib": max(r["peak_reserved"] for r in selected) / GIB,
        "first_peak_frame_zero_based": frame["frame"],
        "peak_action": frame["action"],
    }


@torch.inference_mode()
def main():
    method = os.environ["MEM_VARIANT"]
    assert method in ("native", "a8")
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    cv2.setRNGSeed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    weights = ROOT / "weight/lingbot-map-v2-base-streaming"
    model = load_model(weights / "model_weights.pt", config=weights / "config.json",
                       compile=True, depth=True, max_frames=1024, device="cuda")
    seed = json.loads((DATA / "kitti/07/manifest.json").read_text())["images"][:10]
    model.warmup(seed, output_device="cuda")
    cv2.setRNGSeed(42)
    torch.manual_seed(42)
    gpu_only()
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    stream = Regional(model, "matching")
    model._stream = stream
    if method == "a8":
        tracker = Tracker(stream, "stock_relay", False)
        stream.estimate = tracker.estimate
    init_peak = torch.cuda.max_memory_allocated()
    manifest = json.loads((DATA / "kitti/09/manifest.json").read_text())
    paths = manifest["images"]
    assert len(paths) == manifest["frames"] == 1591
    commits = set(uniform_keyframe_ids(len(paths), prefix=8))
    records = []
    poses = []
    try:
        for index, path in enumerate(paths):
            torch.cuda.reset_peak_memory_stats()
            frame = model.prepare(path).to(model.device)
            stream.rid = index
            write = index in commits
            if method == "native" or write or index - stream.anchor_id >= 8:
                pred = Stream.online(stream, frame, persistent=write)
                if method == "a8" and pred is not None:
                    stream.anchor_update(frame, pred)
                action = "write" if write else "read"
            else:
                pred = stream.online(frame, persistent=False)
                action = "match" if stream.tracked else "fallback"
            torch.cuda.synchronize()
            records.append(dict(frame=index, action=action, peak_allocated=torch.cuda.max_memory_allocated(),
                                peak_reserved=torch.cuda.max_memory_reserved()))
            if pred is not None:
                assert "depth" in pred and "depth_conf" in pred
                poses.extend(pred["poses_c2w"].detach().cpu().float().reshape(-1, 4, 4).numpy().copy())
            del frame, pred
            if (index + 1) % 400 == 0:
                print(method, index + 1, "peak", memory_summary(records, 0, None), flush=True)
        assert len(poses) == len(paths) and stream._count == len(commits)
        gpu_only()
    finally:
        stream.close()
    with np.load(ROOT / "outputs/a8_native_kitti09_full" / f"{method}_r0.npz") as old:
        np.testing.assert_array_equal([r["action"] for r in records], old["actions"])
        np.testing.assert_array_equal(poses, old["poses"])
    summary = dict(method=method, device=torch.cuda.get_device_name(), torch=torch.__version__,
                   post_warmup_allocated_gib=baseline / GIB, stream_init_peak_gib=init_peak / GIB,
                   all=memory_summary(records, 0, None), steady=memory_summary(records, 64, None),
                   prefix_first_eight=memory_summary(records, 0, 8), after_prefix=memory_summary(records, 8, None),
                   actions_poses_match_previous_run_exactly=True)
    assert summary["all"]["peak_allocated_bytes"] >= init_peak
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / (method + ".npz"), actions=[r['action'] for r in records],
                        peak_allocated_bytes=[r['peak_allocated'] for r in records],
                        peak_reserved_bytes=[r['peak_reserved'] for r in records])
    (OUT / (method + ".json")).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
