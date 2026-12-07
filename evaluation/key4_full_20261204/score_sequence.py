"""Score a complete Key4 trajectory using the existing paired benchmark scorer."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "lingbot2_vs_abot_20261130"
sys.path.insert(0, str(BASE))
from score import dump, registered_depth, score


def audit_dense(output, manifest):
    height, width = np.mgrid[64:416:4, 4:636:4]
    x, y = width.ravel(), height.ravel()
    frames = range(0, manifest["frames"], 5)
    paths = sorted((output / "dense").glob("*.npz"))
    if [int(p.stem) for p in paths] != list(frames):
        raise ValueError("7Scenes dense sample IDs differ from the original manifest protocol")
    routes = next((output / name for name in ("routing.npz", "key4_frames.npz")
                   if (output / name).is_file()), None)
    if routes is None:
        raise FileNotFoundError(f"Missing Key4 per-frame routing in {output}")
    with np.load(routes) as data:
        tracked, fallback = data["tracked"], data["fallback"]
    if any(mask.shape != (manifest["frames"],) or mask.dtype != np.bool_ for mask in (tracked, fallback)):
        raise ValueError(f"Invalid native/matching route lengths in {routes}")
    if (tracked & fallback).any():
        raise ValueError(f"Overlapping matching and fallback routes in {routes}")
    counts = {}
    for i, path in zip(frames, paths):
        with np.load(path) as packed:
            if int(packed["frame"]) != i:
                raise ValueError(f"Dense payload frame ID disagrees with filename {path}")
            if not (np.array_equal(packed["x"], x) and np.array_equal(packed["y"], y)):
                raise ValueError(f"RGB pixel IDs differ from the original benchmark in {path}")
            local = packed["local_points"]
            support = packed["supported"]
            if support.dtype != np.bool_ or support.shape != x.shape or local.shape != (x.size, 3):
                raise ValueError(f"Invalid support or geometry shape in {path}")
        rgb = Path(manifest["images"][i])
        depth = registered_depth(rgb.with_name(rgb.name.replace(".color.png", ".depth.png")))
        valid = depth[y, x] > 0
        if not np.isfinite(local).all() or np.any(local[valid, 2] <= 0):
            raise ValueError(f"Actual missing final depth in {path}. Strict shared F1 requires positive depth on the whole GT-valid grid.")
        role = "matched" if tracked[i] else "native_fallback" if fallback[i] else "native_scheduled"
        values = np.array([1, len(x), np.count_nonzero(support), np.count_nonzero(valid),
                           np.count_nonzero(support & valid)], dtype=np.int64)
        for name in ("all", role):
            counts.setdefault(name, np.zeros(5, dtype=np.int64))
            counts[name] += values
    groups = {}
    for name, values in counts.items():
        n, rgb, supported, valid, valid_supported = map(int, values)
        groups[name] = dict(frames=n, rgb_samples=rgb, supported_rgb_samples=supported,
                            gt_valid_samples=valid, supported_gt_valid_samples=valid_supported,
                            rgb_support_percent=100 * supported / rgb,
                            gt_valid_support_percent=100 * valid_supported / valid if valid else None)
    dump(output / "dense_support.json", {
        "groups": groups,
        "definition": "Positive-depth model output from a native frame or supported reprojection. "
                      "Support excludes zero-confidence hole fills. The main cloud scorer receives the "
                      "unchanged final output, including hole fills, on every GT-valid sample. "
                      "Support is diagnostic and never selects samples for F1 or CD.",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    m = json.loads(args.manifest.read_text())
    out = args.output
    inference = json.loads((out / "inference.json").read_text())
    fields = ("dataset", "scene", "frames", "frame_list_sha256")
    if any(inference.get(k) != m[k] for k in fields) or inference.get("status") != "complete":
        raise ValueError(f"Full-sequence manifest mismatch in {out}")
    poses = np.load(out / "poses_raw.npy", mmap_mode="r")
    times = np.load(out / "forward_seconds.npy")
    if poses.shape != (m["frames"], 4, 4) or times.shape != (m["frames"],):
        raise ValueError(f"Incomplete per-frame outputs in {out}")
    if not np.isfinite(times).all() or np.any(times <= 0):
        raise ValueError(f"Invalid per-frame timing in {out}")
    if m["dataset"] == "7scenes":
        audit_dense(out, m)
    score(args.manifest, out)


if __name__ == "__main__":
    main()
