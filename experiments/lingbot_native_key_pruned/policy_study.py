"""Run complete native forwards on independently initialized KITTI clips at several key densities."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from policy import POLICIES, select_keys
from runner import BASE, HERE, RESULTS, ROOT, SCENES, WEIGHTS, load, read, run_scene, save

STUDY = RESULTS.parent / "policy_study"
CPU_PYTHON = ROOT / "env/abot-recon/bin/python"


def clip_inputs(scene, start, requested_count):
    manifest = read(BASE / "data/kitti" / scene / "manifest.json")
    total = manifest["frames"]
    count = total - start if requested_count is None else requested_count
    if start < 0 or count < 8 or start + count > total:
        raise ValueError(f"Clip {scene}[{start}:{start+count}] must have at least 8 frames within {total}")
    images = manifest["images"][start:start+count]
    if len(images) != count:
        raise ValueError("KITTI manifest has an inconsistent frame count")
    digest = hashlib.sha256(json.dumps(images, separators=(",", ":")).encode()).hexdigest()
    return manifest, images, digest


def reusable_trajectory(manifest, start, count, keys, clip_dir, digest, checkpoint):
    if start == 0 and count == manifest["frames"]:
        for folder in (RESULTS / "native" / manifest["scene"], BASE / "results/kitti" / manifest["scene"] / "lingbot2"):
            record = folder / "inference.json"
            if not record.exists():
                continue
            info = read(record)
            native = info["native"]
            saved_keys = info.get("persistent_raw_ids", native.get("persistent_raw_ids"))
            if (info["status"] == "complete" and info["frames"] == count and saved_keys == keys
                    and info["frame_list_sha256"] == manifest["frame_list_sha256"]
                    and native["checkpoint_sha256"] == checkpoint):
                return folder / "poses_raw.npy"
    for record in sorted(clip_dir.glob("*/inference.json")):
        info = read(record)
        if (info["status"] == "complete" and info["persistent_raw_ids"] == keys
                and info["input_sha256"] == digest and info["checkpoint_sha256"] == checkpoint):
            return record.parent / "poses_raw.npy"
    return None


def run(args):
    manifest, images, digest = clip_inputs(args.scene, args.start, args.count)
    count = len(images)
    checkpoint = read(WEIGHTS / "config.json")["sha256"]
    model = None
    clip_dir = args.output_root / args.scene / f"{args.start}_{count}"
    for name in args.policies:
        keys = select_keys(count, name)
        folder = clip_dir / name
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            record = folder / "inference.json"
            identity = dict(dataset="kitti", scene=args.scene, start=args.start, frames=count,
                            policy=name, persistent_raw_ids=keys, input_sha256=digest,
                            checkpoint_sha256=checkpoint, frame_list_sha256=manifest["frame_list_sha256"])
            if record.exists():
                info = read(record)
                if info["status"] != "complete" or any(info.get(k) != v for k, v in identity.items()):
                    raise ValueError(f"Existing clip result uses different inputs or routing: {folder}")
                if np.load(folder / "poses_raw.npy", mmap_mode="r").shape != (count, 4, 4):
                    raise ValueError(f"Invalid completed pose trajectory: {folder}")
                print(f"Complete: {folder}", flush=True)
                continue
            source = reusable_trajectory(manifest, args.start, count, keys, clip_dir, digest, checkpoint)
            if source is not None:
                poses = np.load(source)
                if poses.shape != (count, 4, 4) or not np.isfinite(poses).all():
                    raise ValueError(f"Invalid reference trajectory at {source}")
                print(f"{args.scene}[{args.start}:{args.start+count}] {name}: {len(keys)}/{count} keys (reuse {source})", flush=True)
            else:
                print(f"{args.scene}[{args.start}:{args.start+count}] {name}: {len(keys)}/{count} keys (native forward)", flush=True)
                save(folder / "progress.json", dict(status="running", frames=0, total=count))
                if model is None:
                    model = load("native", None, args.device)
                if model.metadata["checkpoint_sha256"] != checkpoint:
                    raise ValueError("Checkpoint identity mismatch")
                poses, _ = run_scene(model, images, keys, folder, "native")
            with (folder / "poses_raw.tmp").open("wb") as out:
                np.save(out, poses)
            (folder / "poses_raw.tmp").replace(folder / "poses_raw.npy")
            save(record, dict(identity, status="complete", depth_computed=True,
                              source_path=str(source) if source else None,
                              persistent_scene_ids=[args.start + i for i in keys]))
            save(folder / "progress.json", dict(status="complete", frames=count, total=count))
    # The GPU environment omits plotting dependencies of the project's official scorer.
    subprocess.run([str(CPU_PYTHON), str(HERE / "policy_study_score.py"), "--clip", str(clip_dir),
                    "--policies", *args.policies], check=True, env=dict(os.environ, OPENBLAS_NUM_THREADS="1"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, choices=SCENES)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-root", type=Path, default=STUDY)
    run(parser.parse_args())
