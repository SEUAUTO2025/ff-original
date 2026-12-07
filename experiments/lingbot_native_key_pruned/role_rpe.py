"""CPU-only adjacent-frame RPE diagnosis on matched raw KITTI trajectories."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from length_score import OUTPUT, short_result
from policy import POLICIES, result_directory, select_keys
from policy_study import STUDY
from runner import BASE, RESULTS, SCENES, read, save
from score import load_result, normalize_rotations, pose_score
from evaluation.lingbot2_vs_abot_20261130.score import sim3


ROLE = ("key_to_key", "key_to_ordinary", "ordinary_to_key", "ordinary_to_ordinary")
METRICS = ("translation_m", "rotation_deg")


def diagnose(scene, long_method, short_method, policy):
    data = BASE / "data/kitti" / scene
    manifest = read(data / "manifest.json")
    gt = normalize_rotations(np.load(data / "gt.npy"))
    count = len(gt)
    if count != manifest["frames"]:
        raise ValueError(f"Incorrect frame coverage on {scene}")
    long = count > 320
    if long:
        keys = select_keys(count, policy)
        root = result_directory(RESULTS, policy)
        base_info, native = load_result(root, "native", manifest, keys, policy)
        info, routed = load_result(root, long_method, manifest, keys, policy)
        if info["checkpoint_sha256"] != base_info["checkpoint_sha256"]:
            raise ValueError(f"Mismatched checkpoints on {scene}")
        calibration = info["calibration"]
    else:
        checked = short_result(scene, short_method, OUTPUT / "short_static", STUDY)
        native = np.load(Path(checked["matched_native"]) / "poses_raw.npy")
        routed = np.load(Path(checked["source"]) / "poses_raw.npy")
        calibration = checked["calibration"]
        keys = list(range(count))
    key = np.zeros(count, dtype=bool)
    key[keys] = True
    origin, destination = key[:-1], key[1:]
    masks = (origin & destination, origin & ~destination, ~origin & destination, ~origin & ~destination)
    base_score = pose_score(native, gt)
    routed_score = pose_score(routed, gt)
    rows = {}
    for label, mask in zip(ROLE, masks):
        if not long and not mask.any():
            continue
        if not long:
            label = "short_write_to_write"
        stats = {"pairs": int(mask.sum())}
        for k, metric in enumerate(METRICS):
            a, b = (scores[4+k][mask] for scores in (base_score, routed_score))
            for name, values in (("native", a), ("routed", b)):
                stats[f"{name}_{metric}"] = float(np.mean(values**2)**0.5) if len(values) else None
            stats[f"excess_{metric}_sse"] = float((b**2 - a**2).sum())
        rows[label] = stats
    if sum(r["pairs"] for r in rows.values()) != count - 1:
        raise RuntimeError("Adjacent roles do not partition the sequence")
    exact = bool(np.array_equal(native[key], routed[key])) if long else None
    agreement = None
    if long and exact:
        # Both methods produce identical key poses in the same raw coordinate frame.
        # A single scale fitted only to native keys expresses their difference in metres.
        scale, _, _ = sim3(native[key, :3, 3], gt[key, :3, 3])
        delta = scale * (routed[:, :3, 3].astype(float) - native[:, :3, 3].astype(float))
        lengths = np.linalg.norm(delta[~key], axis=1)
        relative = np.swapaxes(native[~key, :3, :3], 1, 2) @ routed[~key, :3, :3]
        angles = np.degrees(Rotation.from_matrix(relative).magnitude())
        agreement = dict(native_key_sim3_scale=float(scale), ordinary_frames=int((~key).sum()),
                         key_max_position_delta_m=float(np.linalg.norm(delta[key], axis=1).max()),
                         ordinary_position_rms_m=float(np.mean(lengths**2)**0.5),
                         ordinary_position_median_m=float(np.median(lengths)),
                         ordinary_position_p95_m=float(np.quantile(lengths, .95)),
                         ordinary_rotation_rms_deg=float(np.mean(angles**2)**0.5))
    return dict(scene=scene, long=long, method=long_method if long else short_method,
                calibration=calibration, frames=count, keys=len(keys), key_poses_exact=exact,
                native_full_sim3_scale=float(base_score[2][0]), routed_full_sim3_scale=float(routed_score[2][0]),
                native_metrics=base_score[0], routed_metrics=routed_score[0], role=rows,
                same_key_gauge=agreement)


def aggregate(records):
    output = {}
    for role in [*ROLE, "short_write_to_write"]:
        groups = [r["role"][role] for r in records if role in r["role"] and r["role"][role]["pairs"]]
        pairs = sum(g["pairs"] for g in groups)
        if not pairs:
            continue
        values = dict(pairs=pairs, sequences=len(groups))
        for metric in METRICS:
            values[f"excess_{metric}_sse"] = sum(g[f"excess_{metric}_sse"] for g in groups)
            for model in ("native", "routed"):
                field = f"{model}_{metric}"
                values[f"{field}_sequence_macro"] = float(np.mean([g[field] for g in groups]))
                values[f"{field}_pair_pooled"] = float((sum(g[field]**2*g["pairs"] for g in groups) / pairs)**0.5)
        output[role] = values
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", nargs="+", choices=SCENES, default=SCENES)
    p.add_argument("--policy", choices=POLICIES, default="cap50")
    p.add_argument("--long-method", choices=("b18", "b20"), default="b18")
    p.add_argument("--short-method", choices=("native", "b12", "b14", "b16", "b18", "b20"), default="b12")
    args = p.parse_args()
    scenes = sorted(args.scene)
    if len(scenes) != len(set(scenes)):
        p.error("Duplicate scene")
    records = [diagnose(s, args.long_method, args.short_method, args.policy) for s in scenes]
    long_rows = [r for r in records if r["long"]]
    if long_rows and any(r["calibration"] != long_rows[0]["calibration"] for r in long_rows):
        raise ValueError("Cannot pool different long calibrations")
    groups = aggregate(records)
    boundary_share = {}
    for metric in METRICS:
        field = f"excess_{metric}_sse"
        total = sum(groups[g][field] for g in ROLE if g in groups)
        cross = sum(groups[g][field] for g in ROLE[1:3] if g in groups)
        boundary_share[metric] = cross/total if total > 0 else None
    summary = dict(scenes=scenes, policy=args.policy, long_method=args.long_method, short_method=args.short_method,
                   protocol="Official per-trajectory full-sequence Sim(3), then RMS adjacent translation and rotation "
                            "errors within raw endpoint role groups. Short static writes are reported separately. "
                            "Pair-pooled and sequence-macro summaries have distinct weights; excess SSE is signed "
                            "routed minus native summed squared error, before square root.",
                   long_transition_share_of_excess_sse=boundary_share, role=groups, per_scene=records)
    tag = "all" if tuple(scenes) == SCENES else "_".join(scenes)
    folder = OUTPUT / "length_router" / args.policy / args.long_method / args.short_method / tag / "adjacent_roles"
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / "summary.json", summary)
    fields = ["scene", "method", "role", "pairs", "native_translation_m", "routed_translation_m",
              "native_rotation_deg", "routed_rotation_deg", "excess_translation_m_sse", "excess_rotation_deg_sse"]
    with (folder / "per_sequence.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for record in records:
            for role, stats in record["role"].items():
                writer.writerow(dict(scene=record["scene"], method=record["method"], role=role, **stats))
    print(f"{len(scenes)} sequences; boundary share of long-branch excess SSE {boundary_share}; {folder}")


if __name__ == "__main__":
    main()
