"""Score the offline length-dependent policy on complete KITTI input sequences."""
import argparse
import csv
from pathlib import Path

import numpy as np

from policy import POLICIES, result_directory
from policy_study import STUDY, clip_inputs
from runner import BASE, RESULTS, SCENES, WEIGHTS, read, save
from score import POSE_FIELDS, aggregate, compare, mean, normalize_rotations, score_poses, select_segments
from short_static import native_reference, validate_spec

OUTPUT = RESULTS.parent


def poses(folder, count):
    value = np.load(folder / "poses_raw.npy", allow_pickle=False)
    if value.shape != (count, 4, 4) or not np.isfinite(value).all():
        raise ValueError(f"Invalid raw trajectory in {folder}")
    return value


def short_result(scene, method, static_root, study_root):
    manifest, images, digest = clip_inputs(scene, 0, None)
    count = len(images)
    if count > 320:
        raise ValueError("The static branch only applies to complete inputs of up to 320 frames")
    ckpt = read(WEIGHTS / "config.json")["sha256"]
    ref = native_reference(study_root, scene, 0, count, digest, ckpt)
    gt = normalize_rotations(np.load(BASE / "data/kitti" / scene / "gt.npy"))
    key_mask = np.ones(count, dtype=bool)
    distance, segments = select_segments(gt, key_mask)
    native = score_poses(poses(ref, count), gt, key_mask, distance, segments)
    archive = BASE / "results/kitti" / scene / "lingbot2"
    old = read(archive / "inference.json")
    all_ids = list(range(count))
    if (len(gt) != count or old["frame_list_sha256"] != manifest["frame_list_sha256"]
            or old["native"]["checkpoint_sha256"] != ckpt or old["native"]["persistent_raw_ids"] != all_ids):
        raise ValueError(f"Historical and current inputs differ for {scene}")
    folder, result, calibration = ref, native, None
    if method != "native":
        folder = static_root / method / scene / f"0_{count}"
        info = read(folder / "inference.json")
        spec, calibration = validate_spec(Path(info["calibration_spec"]), method)
        expected = dict(status="complete", static_pruning=True, dataset="kitti", scene=scene,
                        frames=count, start=0, method=method, checkpoint_sha256=ckpt, calibration=calibration,
                        input_sha256=digest, persistent_raw_ids=all_ids, depth_computed=True)
        routing = dict(key_arrivals=count, read_arrivals=0, key_removed_blocks=spec["blocks"],
                       prefix_removed_blocks=spec["blocks"])
        if (any(info.get(k) != v for k, v in expected.items())
                or any(info["routing"].get(k) != v for k, v in routing.items())):
            raise ValueError(f"Incompatible short static trajectory in {folder}")
        result = score_poses(poses(folder, count), gt, key_mask, distance, segments)
    return dict(scene=scene, frames=count, keys=count, branch="short_full_write", method=method,
                source=str(folder), matched_native=str(ref), checkpoint=ckpt,
                gt_path_m=float(distance[-1]), calibration=calibration, key_agreement=None,
                native=native, routed=result, historical_native=read(archive / "metrics.json")["pose"])


def long_result(root, policy, method, scene):
    raw = compare(result_directory(root, policy), method, scene, policy)
    routed = raw[method] if method == "native" else raw.pop(method)
    return dict(raw, routed=routed, branch="long_native_key", method=method,
                source=str(result_directory(root, policy) / method / scene))


def report(rows, policy, long_method, short_method, output):
    native, routed = (aggregate(rows, tag) for tag in ("native", "routed"))
    historical = {k: mean([r["historical_native"][k] for r in rows]) for k in POSE_FIELDS}
    long_rows = [r for r in rows if r["branch"] == "long_native_key"]
    if long_rows and any(row["calibration"] != long_rows[0]["calibration"] for row in long_rows):
        raise ValueError("Long-sequence calibration differs across scenes")
    agreement = {k: sum(r["key_agreement"][k] for r in long_rows) for k in ("total", "exact", "close")}
    agreement["all_exact"] = agreement["exact"] == agreement["total"] if long_rows else None
    agreement["all_close"] = agreement["close"] == agreement["total"] if long_rows else None
    agreement["comparison"] = "native self-control" if long_method == "native" else "routed versus matched native"
    ratio = routed["ate_m"] / native["ate_m"]
    scenes = [r["scene"] for r in rows]
    complete = tuple(scenes) == SCENES
    summary = dict(
        scenes=scenes, full_kitti=complete, long_policy=policy, long_method=long_method,
        short_method=short_method, short_max_input_frames=320, long_sequences=len(long_rows),
        short_sequences=len(rows)-len(long_rows), macro=dict(native=native, routed=routed),
        historical_native_macro=historical, macro_ate_ratio=ratio, macro_ate_within_10pct=ratio <= 1.10,
        macro_ratio_vs_matched_native={k: routed[k]/native[k] for k in POSE_FIELDS},
        macro_ratio_vs_historical_native={k: routed[k]/historical[k] for k in POSE_FIELDS},
        long_key_agreement=agreement, records=rows,
        full_kitti_b18_gate_pass=(ratio <= 1.10 and agreement["all_exact"]) if complete and long_method == "b18" else None,
        protocol="Whole-sequence inputs, <=320 frames use all-write short method; one Sim(3) per trajectory. "
                 "Equal sequence macro. 100–800 m drift follows score.py. Key pose identity applies to long sequences only.")
    folder = output / policy / long_method / short_method / ("all" if complete else "_".join(scenes))
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / "summary.json", summary)
    with (folder / "per_sequence.csv").open("w", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["scene", "branch", "frames", "keys", "variant", *POSE_FIELDS,
                         "800m_segments", "800m_translation_m", "long_keys_exact", "long_keys_total"])
        for row in rows:
            for name in ("native", "routed"):
                metric = row[name]
                seg = metric["segments"]["800"]["all_frames"]
                keys = row["key_agreement"] if name == "routed" else None
                writer.writerow([row["scene"], row["branch"], row["frames"], row["keys"], name,
                                 *(metric[k] for k in POSE_FIELDS), seg["segments"], seg["translation_m"],
                                 keys["exact"] if keys else "", keys["total"] if keys else ""])
    print(f"{long_method}/{short_method} ({len(rows)} scenes): ATE {routed['ate_m']:.4f} m vs "
          f"{native['ate_m']:.4f} m ({ratio:.4f}x), long keys {agreement['exact']}/{agreement['total']}, {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long-method", choices=["native", "b18", "b20"], required=True)
    parser.add_argument("--short-method", choices=["native", "b12", "b14", "b16", "b18", "b20"],
                        nargs="+", required=True)
    parser.add_argument("--policy", choices=POLICIES, default="cap50")
    parser.add_argument("--scene", choices=SCENES, nargs="+", default=SCENES)
    parser.add_argument("--long-root", type=Path, default=RESULTS)
    parser.add_argument("--static-root", type=Path, default=OUTPUT / "short_static")
    parser.add_argument("--study-root", type=Path, default=STUDY)
    parser.add_argument("--output", type=Path, default=OUTPUT / "length_router")
    args = parser.parse_args()
    if len(set(args.scene)) != len(args.scene) or len(set(args.short_method)) != len(args.short_method):
        parser.error("Duplicate scenes or short methods")
    long_rows = {}
    for scene in sorted(args.scene):
        if read(BASE / "data/kitti" / scene / "manifest.json")["frames"] > 320:
            long_rows[scene] = long_result(args.long_root, args.policy, args.long_method, scene)
    for short in args.short_method:
        rows = [long_rows[scene] if scene in long_rows else
                short_result(scene, short, args.static_root, args.study_root) for scene in sorted(args.scene)]
        report(rows, args.policy, args.long_method, short, args.output)


if __name__ == "__main__":
    main()
