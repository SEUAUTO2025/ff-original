"""Check identical full-worker and sparse-replay poses by absolute KITTI frame ID."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STREAM = ROOT / "outputs/lingbot_prune_streaming"
FULL = ROOT / "outputs/lingbot2_pruning_limit_resume"
REPORTS = STREAM / "full_entry_check"
BENCH = ROOT / "evaluation/lingbot2_vs_abot_20261130"
PREFIX = 80


def load(path):
    return json.loads(path.read_text())


def spec_name(budget, arm):
    cuts = "05-10" if budget == 12 else "05-10_13-14"
    return f"b{budget:02}_{cuts}_shared_history_{arm}_v1"


def compare(budget, arm, case, worker, report, limit=None):
    scene = case["scene"]
    manifest = load(BENCH / "data/kitti" / scene / "manifest.json")
    info = load(worker / "inference.json")
    spec = load(FULL / "specs" / (spec_name(budget, arm) + ".json"))
    entry = info["native"]
    assert info["status"] == "complete" and info["scene"] == scene
    assert entry["pruning_spec"] == spec and entry["depth_enabled"]
    assert info["source_frames"] == case["source_length"] == manifest["frames"]
    assert info["frame_list_sha256"] == manifest["frame_list_sha256"]
    n = limit or manifest["frames"]
    assert info["frames"] == n

    short = STREAM / "results" / f"b{budget}_{arm}" / f"{case['index']:02}.json"
    evidence = load(short)
    assert evidence["complete"] and evidence["scene"] == scene
    assert evidence["cuts"] == spec["cuts"]
    weight_hash = spec["history_correction"]["sha256"]
    assert any(s.endswith(":"+weight_hash) for s in evidence["base_maps"])
    raw = np.asarray(case["raw_ids"], dtype=np.int64)
    ids = raw[raw < n]
    keys = set(entry["persistent_raw_ids"])
    later_commits = ids[(ids >= 8) & np.isin(ids, list(keys))].tolist()
    assert len(later_commits) >= 3
    assert [int(i) for i in ids if i in keys] == [i for i in case["submitted_raw_ids"] if i < n]
    full_pose = np.load(worker / "poses_raw.npy", allow_pickle=False)
    short_pose = np.load(short.with_suffix(".poses.npy"), allow_pickle=False)
    assert full_pose.shape == (n, 4, 4) and short_pose.shape == (len(raw), 4, 4)
    reference = short_pose[raw < n]
    measured = full_pose[ids]
    difference = np.abs(reference-measured)
    if arm == "last":
        off = np.load(STREAM / "results" / f"b{budget}_off" / short.with_suffix(".poses.npy").name,
                      allow_pickle=False)[raw < n]
        active = ids[np.any(reference != off,axis=(1,2))].tolist()
        assert sum(i in keys for i in active) >= 3, "Effective readback from three distinct commits is required"
    else:
        active = []
    result = dict(budget=budget, arm=arm, scene=scene, full_worker_frames=n,
                  source_frames=manifest["frames"], replay_reference_frames=len(raw),
                  common_raw_ids=ids.tolist(), common_frames=len(ids),
                  common_after_bootstrap_commits=later_commits,
                  differs_from_no_history_raw_ids=active, max_abs_pose_diff=float(difference.max()),
                  bitwise_equal=np.array_equal(measured,reference), correction_weights_sha256=weight_hash)
    report.parent.mkdir(parents=True,exist_ok=True)
    temp = report.with_suffix(".tmp")
    temp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    temp.replace(report)
    if not result["bitwise_equal"]:
        raise ValueError(f"Pose mismatch {budget}/{arm}/{scene}, max {difference.max()} in {report}")
    print(f"{budget}/{arm}/{scene}: {len(ids)} exact poses, {len(later_commits)} post-baseline commits",flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("smoke","full"))
    opts = ap.parse_args()
    cases = [c for c in load(STREAM / "frozen_windows.json")["cases"] if c["dataset"]=="kitti"]
    if opts.mode=="smoke":
        case = next(c for c in cases if c["scene"]=="02")
        name = spec_name(16,"last")
        worker = REPORTS / "official_02_first80"
        if not (worker / "inference.json").exists():
            subprocess.run(["bash",str(BENCH/"run_worker.sh"),"lingbot2_prune",
                            "--prune-spec",str(FULL/"specs"/(name+".json")),
                            "--manifest",str(BENCH/"data/kitti/02/manifest.json"),
                            "--limit",str(PREFIX),"--output",str(worker)],check=True)
        compare(16,"last",case,worker,REPORTS/"smoke.json",PREFIX)
    else:
        for budget in (12,16):
            for arm in ("off","last"):
                for case in cases:
                    worker = FULL/"results"/spec_name(budget,arm)/case["scene"]
                    short = STREAM/"results"/f"b{budget}_{arm}"/f"{case['index']:02}.json"
                    if (worker/"inference.json").exists() and short.exists():
                        compare(budget,arm,case,worker,REPORTS/f"{budget}_{arm}_{case['scene']}.json")


if __name__ == "__main__":
    main()
