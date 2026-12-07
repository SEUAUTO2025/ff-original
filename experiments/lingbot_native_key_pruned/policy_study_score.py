"""Score matched, independently initialized policy-study clips with a single full-clip Sim(3)."""
import argparse
import csv
import fcntl
from pathlib import Path
import sys

import numpy as np

from policy import POLICIES, select_keys
from runner import BASE, ROOT, read, save

sys.path.insert(0, str(ROOT))
from evaluation.lingbot2_vs_abot_20261130.score import pose_score

FIELDS = ("ate_m", "rpe_translation_m", "rpe_rotation_deg")


def score_clip(clip, requested):
    with (clip / ".score.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = {}
        for record in sorted(clip.glob("*/inference.json")):
            info = read(record)
            name = info["policy"]
            if name not in POLICIES or name != record.parent.name or info["status"] != "complete":
                raise ValueError(f"Invalid policy record at {record}")
            count, start, scene = info["frames"], info["start"], info["scene"]
            expected = select_keys(count, name)
            if expected != info["persistent_raw_ids"] or [start + i for i in expected] != info["persistent_scene_ids"]:
                raise ValueError(f"Incorrect schedule at {record}")
            if clip.name != f"{start}_{count}" or clip.parent.name != scene:
                raise ValueError(f"Invalid clip identity at {record}")
            gt = np.load(BASE / "data/kitti" / scene / "gt.npy")[start:start + count]
            pred = np.load(record.parent / "poses_raw.npy")
            metrics = pose_score(pred, gt)[0]
            rows[name] = dict(**metrics, keys=len(expected), key_fraction=len(expected) / count,
                              path_m=float(np.linalg.norm(np.diff(gt[:, :3, 3], axis=0), axis=1).sum()),
                              frames=count, start=start, scene=scene, input_sha256=info["input_sha256"],
                              checkpoint_sha256=info["checkpoint_sha256"])
        if not rows or any(p not in rows for p in requested):
            raise ValueError(f"Incomplete selection {requested} in {clip}")
        if len({(r["frames"], r["start"], r["scene"], r["input_sha256"], r["checkpoint_sha256"]) for r in rows.values()}) != 1:
            raise ValueError(f"Cannot score methods with mismatched inputs at {clip}")
        for name, row in rows.items():
            if "legacy" in rows:
                row["ratio_vs_legacy"] = {k: row[k]/rows["legacy"][k] if rows["legacy"][k] > 0 else None for k in FIELDS}
            save(clip / name / "metrics.json", row)
        save(clip / "summary.json", dict(protocol="whole-clip Sim(3), all-frame ATE and adjacent RPE RMS",
                                         rows=rows))
    return rows


def aggregate(root, requested):
    completed = []
    for path in sorted(root.glob("*/*/summary.json")):
        rows = read(path)["rows"]
        if all(p in rows for p in requested):
            completed.append((path.parent, rows))
    if not completed:
        raise ValueError("No clips completed for every requested policy")
    macro = {}
    for p in requested:
        data = [rows[p] for _, rows in completed]
        macro[p] = {k: float(np.mean([r[k] for r in data])) for k in FIELDS}
        macro[p].update(keys=sum(r["keys"] for r in data), frames=sum(r["frames"] for r in data))
        if all("legacy" in rows for _, rows in completed):
            macro[p]["macro_ratio_vs_legacy"] = {
                k: macro[p][k] / np.mean([rows["legacy"][k] for _, rows in completed]) for k in FIELDS}
            macro[p]["largest_clip_ratio_vs_legacy"] = {
                k: max((row["ratio_vs_legacy"][k] for row in data if row["ratio_vs_legacy"][k] is not None),
                       default=None) for k in FIELDS}
    out = root / "reports" / "_".join(requested)
    out.mkdir(parents=True, exist_ok=True)
    save(out / "summary.json", dict(clips=[str(path.relative_to(root)) for path, _ in completed],
                                    macro=macro, weighting="one vote per complete clip, shared across policies"))
    with (out / "per_clip.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scene", "start", "frames", "path_m", "policy", "keys", *FIELDS])
        for _, rows in completed:
            for p in requested:
                row = rows[p]
                writer.writerow([row["scene"], row["start"], row["frames"], row["path_m"], p,
                                 row["keys"], *[row[k] for k in FIELDS]])
    print(f"{len(completed)} matched clips -> {out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--clip", type=Path)
    group.add_argument("--root", type=Path)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    args = parser.parse_args()
    if args.root:
        aggregate(args.root, args.policies)
    else:
        rows = score_clip(args.clip, args.policies)
        print(f"{args.clip}: " + ", ".join(f"{p} {rows[p]['ate_m']:.4f}m" for p in args.policies), flush=True)
