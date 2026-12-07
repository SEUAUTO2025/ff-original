"""Audit state isolation, depth edits, routing budgets, and repeated steady-state latency."""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "outputs/surface_budget/ling"
POLICIES = ["fixed", "guided", "border", "gate_guided", "gate_border"]


def read_json(path):
    return json.loads(path.read_text())


def load(path):
    with np.load(path) as data:
        return dict(data)


def max_diff(a, b):
    return float(np.max(np.abs(a - b), initial=0))


def audit(folder):
    match = load(folder / "matching.npz")
    full = load(folder / "full.npz")
    tracked = match["tracked"]
    key = match["key"]
    modes = POLICIES + [
        m for m in ("quarter_guided", "quarter_border", "burst_guided", "quarter_memory", "quarter_border_memory")
        if (folder / f"{m}.r3.json").exists()
    ]
    policies = {m: load(folder / f"{m}.npz") for m in modes}
    calls = {m: a["roi"].any(axis=(1, 2)) for m, a in policies.items()}
    row = {
        "clip": folder.name,
        "scored": len(key),
        "tracked": int(tracked.sum()),
        "keys": int(key.sum()),
        "matched_gate_budget": np.array_equal(calls["gate_guided"], calls["gate_border"]),
        "matched_ungated_budget": all(np.array_equal(calls[m], tracked) for m in ("fixed", "guided", "border")),
        "modes": {},
    }
    if "quarter_border" in calls and "quarter_guided" in calls:
        row["matched_quarter_budget"] = np.array_equal(calls["quarter_border"], calls["quarter_guided"])
        row["quarter_schedule_ids"] = match["ids"][calls["quarter_guided"]].tolist()
    for mode, a in {"full": full, "matching": match, **policies}.items():
        # FPS is the reciprocal of the mean per-frame time across both 80-frame runs.
        repeats = [read_json(folder / f"{mode}.r{i}.json") for i in (2, 3)]
        metrics = {
            "steady_fps": float(1 / np.mean([1 / r["fps"] for r in repeats])),
            "repeat_fps": [r["fps"] for r in repeats],
            "repeat_p95_ms": [r["p95_ms"] for r in repeats],
            "peak_allocated_gib": max(r["GiB"] for r in repeats),
        }
        row["modes"][mode] = metrics
        if mode in policies:
            repair = a["repair"]
            memory = a.get("memory", np.zeros_like(repair))
            if mode in ("quarter_memory", "quarter_border_memory"):
                q = policies["quarter_guided" if mode == "quarter_memory" else "quarter_border"]
                metrics.update(
                    identical_crop_pixels=np.array_equal(a["roi"], q["roi"]),
                    identical_neural_repair_pixels=np.array_equal(repair, q["repair"]),
                    identical_pose=np.array_equal(a["pose"], q["pose"]),
                    identical_K=np.array_equal(a["K"], q["K"]),
                    altered_depth_outside_memory_max=max_diff(a["z"][~memory], q["z"][~memory]),
                    altered_conf_outside_memory_max=max_diff(a["conf"][~memory], q["conf"][~memory]),
                    overlap_neural_repair=int((memory & repair).sum()),
                    filled_supported_count=int((memory & (q["conf"] != 0)).sum()),
                    written_untracked_count=int(memory[~tracked].sum()),
                    added_pixels=int(memory.sum()),
                    added_frames=int(memory.any(axis=(1, 2)).sum()),
                )
            roi = a["roi"]
            active = calls[mode]
            metrics.update(
                tracked_equal=np.array_equal(a["tracked"], tracked),
                tracked_pose_max_absolute_difference=max_diff(a["pose"][tracked], match["pose"][tracked]),
                pose_max_absolute_difference=max_diff(a["pose"], match["pose"]),
                key_depth_max_absolute_difference=max_diff(a["z"][key], full["z"][key]),
                outside_edits_depth_max_absolute_difference=max_diff(a["z"][~(repair | memory)], match["z"][~(repair | memory)]),
                edits_outside_crop=int((repair & ~roi).sum()),
                roi_calls=int(active.sum()),
                active_frame_mean_ms=float(1000 * a["sec"][active].mean()) if active.any() else None,
                skipped_tracked_mean_ms=float(1000 * a["sec"][tracked & ~active].mean()) if (tracked & ~active).any() else None,
                paired_matching_active_mean_ms=float(1000 * match["sec"][active].mean()) if active.any() else None,
                nontracked_calls=int((active & ~tracked).sum()),
                crop_area=int(roi[active].sum(axis=(1, 2)).max(initial=0)),
                edits_total=int(repair.sum()),
                warm_pose_max_absolute_difference=max_diff(a["warm_pose"], full["warm_pose"]),
            )
    if (folder / "key4.r3.json").exists():
        k4 = load(folder / "key4.npz")
        actual = k4["native_key"]
        # Relative cadence includes 16 warm frames before the first scored ID.
        j = np.arange(16, 16 + len(key))
        np.testing.assert_array_equal(actual, ((j - 7) % 4) == 0)
        np.testing.assert_array_equal(k4["key"], match["key"])
        row["key4_control"] = {
            "persistent_writes_scored": int(actual.sum()),
            "extra_persistent_writes_scored": int((actual & ~key).sum()),
            "tracked_scored": int(k4["tracked"].sum()),
            "fallback_native_reads_scored": int((~k4["tracked"] & ~actual).sum()),
        }
        repeats = [read_json(folder / f"key4.r{i}.json") for i in (2, 3)]
        row["modes"]["key4"] = {
            "steady_fps": float(1 / np.mean([1 / r["fps"] for r in repeats])),
            "repeat_fps": [r["fps"] for r in repeats],
            "peak_allocated_gib": max(r["GiB"] for r in repeats),
        }
    return row


def main():
    complete = [d for d in sorted(OUT.iterdir()) if d.is_dir() and (d / "full.r3.json").exists()]
    if not complete:
        return
    rows = [audit(folder) for folder in complete]
    path = OUT / "checks.json"
    path.write_text(json.dumps(rows, indent=2))
    for r in rows:
        for m, a in r["modes"].items():
            print(r["clip"], m, round(a["steady_fps"], 2), a.get("roi_calls"), a.get("pose_max_absolute_difference"), a.get("outside_edits_depth_max_absolute_difference"))


if __name__ == "__main__":
    main()
