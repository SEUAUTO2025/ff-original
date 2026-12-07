"""Score completed, schedule-matched KITTI runs against ground truth on CPU."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from policy import POLICIES, result_directory, result_policy_name, select_keys
from runner import BASE, RESULTS, ROOT, SCENES, read, save

sys.path.insert(0, str(ROOT))
from evaluation.lingbot2_vs_abot_20261130.score import pose_score
from experiments.lingbot_key_restore.metrics import normalize_rotations, rms, segment_error

LENGTHS = tuple(range(100, 801, 100))
POSE_FIELDS = ("ate_m", "rpe_translation_m", "rpe_rotation_deg")


def load_result(root, method, manifest, keys, policy):
    folder = root / method / manifest["scene"]
    info = read(folder / "inference.json")
    required = dict(status="complete", dataset="kitti", scene=manifest["scene"], method=method,
                    frames=manifest["frames"], frame_list_sha256=manifest["frame_list_sha256"],
                    persistent_raw_ids=keys, policy=result_policy_name(policy), depth_computed=True)
    if any(info.get(k) != v for k, v in required.items()):
        raise ValueError(f"Invalid schedule, identity or frame coverage in {folder}")
    raw = np.load(folder / "poses_raw.npy")
    if raw.shape != (manifest["frames"], 4, 4) or not np.isfinite(raw).all():
        raise ValueError(f"Invalid trajectory at {folder}")
    return info, raw


def select_segments(gt, key_mask):
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(gt[:, :3, 3], axis=0), axis=1))]
    starts = np.arange(0, len(gt), 10)
    selections = {}
    for length in LENGTHS:
        goals = np.searchsorted(distance, distance[starts] + length, side="left")
        valid = goals < len(gt)
        first, last = starts[valid], goals[valid]
        ordinary = ~key_mask[first] & ~key_mask[last]
        selections[str(length)] = dict(all_frames=dict(starts=first, ends=last),
                                       ordinary_endpoints=dict(starts=first[ordinary], ends=last[ordinary]))
    return distance, selections


def score_poses(raw, gt, key_mask, distance, selections):
    metrics, aligned, (scale, _, _), position_errors, displacement_errors, angle_errors = pose_score(raw, gt)
    ordinary = ~key_mask
    ordinary_pairs = ordinary[:-1] & ordinary[1:]
    return dict(**metrics, sim3_scale=float(scale), ordinary_ate_m=rms(position_errors, ordinary),
                ordinary_pair_rpe_translation_m=rms(displacement_errors, ordinary_pairs),
                ordinary_pair_rpe_rotation_deg=rms(angle_errors, ordinary_pairs),
                segments={length: {role: segment_error(aligned, gt, distance, ids, int(length))
                                   for role, ids in by_role.items()} for length, by_role in selections.items()})


def mean(values):
    valid = [v for v in values if v is not None]
    return float(np.mean(valid)) if valid else None


def aggregate(records, method):
    rows = [record[method] for record in records]
    result = {name: mean([r[name] for r in rows]) for name in (
        *POSE_FIELDS, "ordinary_ate_m", "ordinary_pair_rpe_translation_m", "ordinary_pair_rpe_rotation_deg")}
    result["segments"] = {}
    for length in map(str, LENGTHS):
        result["segments"][length] = {}
        for role in ("all_frames", "ordinary_endpoints"):
            groups = [r["segments"][length][role] for r in rows]
            valid = [g for g in groups if g["segments"] > 0]
            result["segments"][length][role] = dict(
                sequences=len(valid), segments=sum(g["segments"] for g in valid),
                **{name: mean([g[name] for g in valid]) for name in
                   ("translation_m", "rotation_deg", "translation_pct", "rotation_deg_per_100m")})
    return result


def compare(root, method, scene, policy="quarter"):
    data = BASE / "data/kitti" / scene
    manifest = read(data / "manifest.json")
    gt = normalize_rotations(np.load(data / "gt.npy"))
    keys = select_keys(len(gt), policy)
    key_mask = np.zeros(len(gt), dtype=bool)
    key_mask[keys] = True
    distance, segments = select_segments(gt, key_mask)
    native_info, native = load_result(root, "native", manifest, keys, policy)
    info, hybrid = load_result(root, method, manifest, keys, policy)
    if info["checkpoint_sha256"] != native_info["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint mismatch on {scene}")
    native_keys, hybrid_keys = native[keys], hybrid[keys]
    equal = np.all(native_keys == hybrid_keys, axis=(1, 2))
    close = np.all(np.isclose(native_keys, hybrid_keys, rtol=2e-5, atol=2e-5), axis=(1, 2))
    archive = BASE / "results/kitti" / scene / "lingbot2"
    previous = read(archive / "inference.json")
    if (previous["frame_list_sha256"] != manifest["frame_list_sha256"]
            or previous["native"]["checkpoint_sha256"] != native_info["checkpoint_sha256"]):
        raise ValueError(f"Archived protocol uses a different input or checkpoint on {scene}")
    archived_pose = read(archive / "metrics.json")["pose"]
    old_keys = previous["native"]["persistent_raw_ids"]
    scores = {"native": score_poses(native, gt, key_mask, distance, segments)}
    if method != "native":
        scores[method] = score_poses(hybrid, gt, key_mask, distance, segments)
    return dict(scene=scene, frames=len(gt), keys=len(keys), checkpoint=info["checkpoint_sha256"],
                gt_path_m=float(distance[-1]), calibration=info["calibration"],
                historical_native=dict(**archived_pose, keys=len(old_keys), same_keys=old_keys == keys),
                key_agreement=dict(exact=int(equal.sum()), close=int(close.sum()), total=len(keys),
                                   max_abs=float(np.max(np.abs(native_keys - hybrid_keys))),
                                   out_of_tolerance_raw_ids=np.asarray(keys)[~close].tolist()),
                **scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=("b18", "b20"))
    parser.add_argument("--scene", choices=SCENES, nargs="+", default=SCENES)
    parser.add_argument("--output-root", type=Path, default=RESULTS)
    parser.add_argument("--policy", choices=POLICIES, default="quarter")
    args = parser.parse_args()
    if len(set(args.scene)) != len(args.scene):
        parser.error("duplicate sequence")
    scenes = sorted(args.scene)
    methods = ("native", args.method)
    root = result_directory(args.output_root, args.policy)
    records = [compare(root, args.method, scene, args.policy) for scene in scenes]
    if any(r["calibration"] != records[0]["calibration"] for r in records):
        raise ValueError("Calibration differs across sequences")
    macro = {m: aggregate(records, m) for m in methods}
    exact = sum(r["key_agreement"]["exact"] for r in records)
    close = sum(r["key_agreement"]["close"] for r in records)
    key_count = sum(r["keys"] for r in records)
    ratio = macro[args.method]["ate_m"] / macro["native"]["ate_m"]
    historical = {name: mean([row["historical_native"][name] for row in records]) for name in POSE_FIELDS}
    summary = dict(scenes=scenes, method=args.method, policy=args.policy, macro=macro, records=records,
                   key_agreement=dict(exact=exact, close=close, total=key_count),
                   macro_ate_ratio=ratio, macro_ate_within_10pct=bool(ratio <= 1.1),
                   historical_native_macro=historical,
                   policy_native_vs_historical_native_ate_ratio=macro["native"]["ate_m"] / historical["ate_m"],
                   combined_vs_historical_native_ate_ratio=macro[args.method]["ate_m"] / historical["ate_m"],
                   all_keys_close=bool(close == key_count),
                   protocol=dict(alignment="single whole-sequence Sim(3) per method, reference pose_score",
                                 pose_metrics="all-frame ATE and adjacent RPE, RMS per scene; unweighted scene means",
                                 segments="starts every 10 frames; first end at or beyond GT path distance; errors on aligned poses; mean per segment then equal weight per supported scene",
                                 key_agreement="raw C2W poses before Sim(3); isclose rtol=atol=2e-5"))
    suffix = "all" if tuple(scenes) == SCENES else "_".join(scenes)
    if args.policy == "quarter":
        summary["quarter_native_vs_historical_native_ate_ratio"] = summary["policy_native_vs_historical_native_ate_ratio"]
    folder = root / "scores" / args.method / suffix
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / "summary.json", summary)
    with (folder / "per_sequence.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("scene", "frames", "keys", "method", *POSE_FIELDS, "ordinary_ate_m",
                         "800m_segments", "800m_translation_m", "800m_ordinary_segments",
                         "800m_ordinary_translation_m", "key_poses_exact", "key_poses_close"))
        for row in records:
            for m in methods:
                metrics = row[m]
                seg = metrics["segments"]["800"]
                writer.writerow((row["scene"], row["frames"], row["keys"], m,
                                 *(metrics[name] for name in POSE_FIELDS), metrics["ordinary_ate_m"],
                                 seg["all_frames"]["segments"], seg["all_frames"]["translation_m"],
                                 seg["ordinary_endpoints"]["segments"], seg["ordinary_endpoints"]["translation_m"],
                                 row["key_agreement"]["exact"] if m != "native" else "",
                                 row["key_agreement"]["close"] if m != "native" else ""))
    print(f"{len(scenes)} sequences: native ATE {macro['native']['ate_m']:.4f} m, "
          f"{args.method} {macro[args.method]['ate_m']:.4f} m ({ratio:.4f}x); "
          f"keys exact {exact}/{key_count}, close {close}/{key_count}; {folder}", flush=True)


if __name__ == "__main__":
    main()
