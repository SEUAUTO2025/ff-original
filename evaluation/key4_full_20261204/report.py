"""Refresh per-sequence metrics and matched native/Key4 dataset summaries."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "lingbot2_vs_abot_20261130"
OUTPUT = HERE.parents[1] / "outputs" / HERE.name
POSE = ("ate_m", "rpe_translation_m", "rpe_rotation_deg")
CLOUD = ("accuracy_m", "completeness_m", "cd_m", "f1_05_percent", "f1_25_percent",
         "precision_05_percent", "recall_05_percent", "precision_25_percent", "recall_25_percent")
RATE = ("full_fps_after64", "window_fps_after64")
MEMORY = ("full_peak_allocated_gib_after64", "window_peak_allocated_gib_after64")
COMPARED = POSE + CLOUD + RATE + MEMORY


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def write_csv(path, records):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="") as f:
        columns = list(dict.fromkeys(k for r in records for k in r))
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)


def sequence(folder, expected, variant):
    dataset, scene, model, frames = expected
    path = folder / "results" / dataset / scene / model
    inference = read(path / "inference.json")
    complete_inference = inference.get("status") == "complete" and inference.get("frames") == frames
    metrics = read(path / "metrics.json") if complete_inference else {}
    scored = metrics.get("status") == "complete" and metrics.get("frames") == frames
    row = dict(dataset=dataset, scene=scene, model=model, variant=variant, frames=frames,
               inference_complete=complete_inference, score_complete=scored)
    if not complete_inference:
        return row
    if scored:
        row.update({k: metrics["pose"][k] for k in POSE})
        if dataset == "7scenes":
            row.update(metrics["dense"]["geometry_sim3_icp"])
    if variant == "key4":
        for key in ("scheduled", "fallback", "matched", "native_forwards"):
            if key in inference:
                row[key] = inference[key]
        if "matched" in row:
            row["matched_frames_percent"] = 100 * row["matched"] / frames
        if dataset == "7scenes":
            support = read(path / "dense_support.json").get("groups", {})
            for key in ("all", "matched"):
                for scope in ("rgb", "gt_valid"):
                    if key in support:
                        row[f"{key}_{scope}_support_percent"] = support[key][f"{scope}_support_percent"]
    if read(path / "timing_context.json").get("exclusive_gpu_verified") is False:
        row["timing_context"] = "shared GPU; quality only"
        return row
    eff_path = path if (path / "efficiency.json").exists() else path.with_name(model + "_efficiency")
    eff = read(eff_path / "efficiency.json")
    end = min(frames, 512)
    if eff.get("warmup_frames") == 64 and eff.get("frames") == end - 64:
        row["window_fps_after64"] = eff["fps"]
        row["window_peak_allocated_gib_after64"] = eff["peak_allocated_gib"]
        if end == frames:
            row["full_peak_allocated_gib_after64"] = eff["peak_allocated_gib"]
    full_eff = read(path / "efficiency_full.json")
    if full_eff.get("warmup_frames") == 64 and full_eff.get("frames") == frames - 64:
        row["full_peak_allocated_gib_after64"] = full_eff["peak_allocated_gib"]
    timepath = path / "forward_seconds.npy"
    if not timepath.exists():
        timepath = eff_path / "forward_seconds.npy"
    if timepath.is_file():
        t = np.load(timepath, mmap_mode="r")
        if t.shape == (frames,) and np.isfinite(t[64:]).all() and (t[64:] > 0).all():
            row["full_fps_after64"] = float((frames - 64) / t[64:].sum(dtype=np.float64))
    return row


def summarize(output):
    with (BASE / "per_sequence.csv").open() as f:
        expected = [(r["dataset"], r["scene"], r["model"], int(r["frames"])) for r in csv.DictReader(f)]
    rows, summary, flattened = [], [], []
    groups = {}
    for item in expected:
        native = sequence(BASE, item, "native")
        key4 = sequence(output, item, "key4")
        rows.extend((native, key4))
        groups.setdefault((item[0], item[2]), []).append((native, key4))
    for (dataset, model), pairs in groups.items():
        counts = dict(dataset=dataset, model=model, expected=len(pairs),
                      inferred=sum(b["inference_complete"] for _, b in pairs),
                      scored=sum(b["score_complete"] for _, b in pairs))
        per_metric = {}
        for k in COMPARED:
            if k in CLOUD and dataset != "7scenes":
                continue
            available = [b[k] for _, b in pairs if k in b]
            same = [(a, b) for a, b in pairs if k in a and k in b]
            same_native = mean(a[k] for a, _ in same) if same else None
            same_key4 = mean(b[k] for _, b in same) if same else None
            data = dict(key4_n=len(available), key4_all_macro=mean(available) if available else None,
                        paired_n=len(same), native_paired_macro=same_native, key4_paired_macro=same_key4,
                        key4_minus_native=(same_key4 - same_native) if same else None)
            if k in RATE:
                data["speedup"] = (same_key4 / same_native) if same else None
            if k in MEMORY:
                data["reduction_percent"] = (100 * (1 - same_key4 / same_native)) if same else None
            per_metric[k] = data
            flattened.append(dict(**counts, metric=k, **data))
        summary.append(dict(**counts, metrics=per_metric))
    write_csv(output / "per_sequence.csv", rows)
    write_csv(output / "summary.csv", flattened)
    obj = dict(expected=len(expected), inferred=sum(a["inferred"] for a in summary),
               scored=sum(a["scored"] for a in summary), datasets=summary, baseline=str(BASE),
               protocol=dict(
                   scope="KITTI 00–10, seven VBR processed_aligned sequences, seven 7Scenes seq-01 sequences. Every frame has a prediction. 7Scenes seq-01 is the established reconstruction benchmark subset.",
                   quality="One full-sequence Sim(3), ATE RMSE, adjacent-frame translation/rotation RPE RMSE. 7Scenes uses the shared RGB grid on every fifth frame, RGB-registered GT, geometry Sim(3) + ICP. Filled depths contribute; support only appears as a diagnostic.",
                   runtime="Both rates exclude the first 64 frames. full uses [64,N), window uses [64,min(512,N)). Synchronized processing after input upload includes all Key4 matching, fallback and reprojection. Old ABot speed-only runs may cover only the initial window. Full peak recorded separately when available.",
                   aggregation="Each sequence has equal weight. Comparative means use only sequences where both variants have that metric. Speedup is the ratio of the two paired macro FPS values. Empty full-sequence baseline values mean unmeasured."))
    tmp = output / "summary.json.tmp"
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(output / "summary.json")
    print(f"{obj['inferred']}/{obj['expected']} inferred; {obj['scored']}/{obj['expected']} scored; {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    out = parser.parse_args().output_root
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        summarize(out)
