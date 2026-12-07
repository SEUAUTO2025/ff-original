"""Evaluate calibrated static pruning on complete independently initialized KITTI clips of at most 320 frames."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from policy_study import CPU_PYTHON, STUDY, clip_inputs
from runner import BASE, HERE, RESULTS, ROOT, SCENES, WEIGHTS, file_hash, load, read, run_scene, save

ARCHIVE = ROOT / "outputs/lingbot2_pruning_limit_resume"
DEFAULT_SPECS = {
    "b12": ARCHIVE / "specs/b12_01-01_05-05_07-10_typed_rollout_dense_v1.json",
    "b14": ARCHIVE / "specs/b14_01-01_05-10_typed_rollout_dense_v1.json",
    "b16": ARCHIVE / "specs/b16_01-01_05-10_12-12_typed_rollout_dense_v1.json",
}


def parse_clip(text):
    try:
        scene, first, frames = text.split(":")
        start, count = int(first), int(frames)
        if scene not in SCENES or start < 0 or not 8 <= count <= 320:
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError("clips must be SCENE:START:COUNT, with 8 to 320 frames")
    return scene, start, count


def validate_spec(path, method):
    spec = read(path)
    if spec["blocks"] != int(method[1:]) or spec["kind"] != "typed" or "history_correction" in spec:
        raise ValueError(f"Invalid static dense spec for {method}: {path}")
    if "native_key" in spec["method"]:
        raise ValueError("The selected map was trained on native-key transient reads, not static dense rollout")
    if method in ("b18", "b20") and spec["method"] != "short_static_dense_rollout_v1":
        raise ValueError("Expected dense static calibration fitted to full-write short clips")
    hashes = [file_hash(p) for p in spec["maps"]]
    if "map_sha256" in spec and spec["map_sha256"] != hashes:
        raise ValueError("Static calibration map hash mismatch")
    if method in DEFAULT_SPECS:
        if spec != read(DEFAULT_SPECS[method]):
            raise ValueError("Expected the original dense B14/B16 specification")
        ready = read(ARCHIVE / "state_calibration/dense" / f"{method}_ready.json")
        if hashes != ready["sha256"]:
            raise ValueError("Archived dense B14/B16 calibration changed")
    return spec, dict(spec_sha256=file_hash(path), map_sha256=hashes)


def native_reference(study_root, scene, start, count, digest, checkpoint):
    ref = study_root / scene / f"{start}_{count}" / "legacy"
    meta = read(ref / "inference.json")
    check = dict(status="complete", scene=scene, start=start, frames=count, input_sha256=digest,
                 persistent_raw_ids=list(range(count)), checkpoint_sha256=checkpoint)
    if any(meta.get(k) != v for k, v in check.items()):
        raise ValueError(f"Reference must use the same inputs, checkpoint, initialization and dense writes: {ref}")
    return ref


def archived_static(spec, manifest, start, count, checkpoint):
    if start or count != manifest["frames"] or spec.get("id") not in {p.stem for p in DEFAULT_SPECS.values()}:
        return None
    folder = ARCHIVE / "results" / spec["id"] / manifest["scene"]
    info = read(folder / "inference.json")
    native = info["native"]
    if (info["status"] == "complete" and info["frames"] == count and not info["speed_only"]
            and info["frame_list_sha256"] == manifest["frame_list_sha256"] and native["pruning_spec"] == spec
            and native["checkpoint_sha256"] == checkpoint and native["depth_enabled"]
            and native["persistent_raw_ids"] == list(range(count))):
        return folder / "poses_raw.npy"
    return None


def run(args, path):
    spec, hashes = validate_spec(path, args.method)
    checkpoint = read(WEIGHTS / "config.json")["sha256"]
    model = None
    for scene, start, count in args.clips:
        manifest, images, digest = clip_inputs(scene, start, count)
        ref = native_reference(args.study_root, scene, start, count, digest, checkpoint)
        folder = args.output_root / args.method / scene / f"{start}_{count}"
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            keys = list(range(count))
            identity = dict(method=args.method, dataset="kitti", scene=scene, start=start, frames=count,
                            checkpoint_sha256=checkpoint, input_sha256=digest, calibration=hashes,
                            persistent_raw_ids=keys, static_pruning=True)
            record = folder / "inference.json"
            if record.exists():
                old = read(record)
                if old["status"] != "complete" or any(old.get(k) != v for k, v in identity.items()):
                    raise ValueError(f"Cannot reuse incompatible results in {folder}")
                continue
            source = archived_static(spec, manifest, start, count, checkpoint)
            if source:
                poses = np.load(source)
                routing = dict(key_arrivals=count, read_arrivals=0, prefix_removed_blocks=spec["blocks"],
                               key_removed_blocks=spec["blocks"], persistent_global_layers=24-spec["blocks"]//2)
                print(f"Reuse same all-frame trajectory {source}", flush=True)
            else:
                if model is None:
                    sys.path.insert(0, str(ROOT / "evaluation/lingbot2_pruning_kitti"))
                    from variant import install
                    model = load("native", None, args.device)
                    install(model, path)
                    if model.metadata["checkpoint_sha256"] != checkpoint or model.metadata["pruning_spec"] != spec:
                        raise ValueError("Wrong model or pruning configuration")
                print(f"Run static {args.method} {scene}[{start}:{start+count}], all {count} frames write history", flush=True)
                save(folder / "progress.json", dict(status="running", frames=0, total=count))
                poses, routing = run_scene(model, images, keys, folder, "static_" + args.method)
            if poses.shape != (count, 4, 4) or not np.isfinite(poses).all():
                raise ValueError(f"Invalid pose trajectory: {folder}")
            with (folder / "poses_raw.tmp").open("wb") as f:
                np.save(f, poses)
            (folder / "poses_raw.tmp").replace(folder / "poses_raw.npy")
            save(record, dict(identity, status="complete", calibration_spec=str(path), depth_computed=True,
                              routing=routing, native_reference=str(ref), reused_from=str(source) if source else None))
            save(folder / "progress.json", dict(status="complete", frames=count, total=count))


def score(args):
    sys.path.insert(0, str(ROOT))
    from evaluation.lingbot2_vs_abot_20261130.score import pose_score
    checkpoint = read(WEIGHTS / "config.json")["sha256"]
    rows = []
    for scene, start, count in args.clips:
        _, _, digest = clip_inputs(scene, start, count)
        ref = native_reference(args.study_root, scene, start, count, digest, checkpoint)
        folder = args.output_root / args.method / scene / f"{start}_{count}"
        info = read(folder / "inference.json")
        if info["input_sha256"] != digest or info["persistent_raw_ids"] != list(range(count)) or info["method"] != args.method:
            raise ValueError(f"Inconsistent static clip {folder}")
        gt = np.load(BASE / "data/kitti" / scene / "gt.npy")[start:start+count]
        native = pose_score(np.load(ref / "poses_raw.npy"), gt)[0]
        pruned = pose_score(np.load(folder / "poses_raw.npy"), gt)[0]
        row = dict(scene=scene, start=start, frames=count, native=native, pruned=pruned,
                   ratio_vs_native={k: pruned[k]/native[k] if native[k] else None for k in native},
                   calibration=info["calibration"])
        save(folder / "metrics.json", row)
        rows.append(row)
        print(f"{scene}/{start}_{count} {args.method} ATE {pruned['ate_m']:.4f} vs native {native['ate_m']:.4f} m", flush=True)
    if any(r["calibration"] != rows[0]["calibration"] for r in rows):
        raise ValueError("Clip results use different calibration maps")
    macro = {m: {k: float(np.mean([r[m][k] for r in rows])) for k in rows[0][m]} for m in ("native","pruned")}
    ratios = {k: macro["pruned"][k]/macro["native"][k] if macro["native"][k] else None for k in macro["native"]}
    name = "__".join(f"{s}-{i}-{n}" for s,i,n in sorted(args.clips))
    out = args.output_root / args.method / "reports"
    out.mkdir(parents=True, exist_ok=True)
    save(out / f"{name}.json", dict(method=args.method, samples=rows, macro=macro, macro_ratio_vs_native=ratios))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=("b12","b14","b16","b18","b20"), required=True)
    p.add_argument("--spec", type=Path)
    p.add_argument("--clips", nargs="+", type=parse_clip, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--study-root", type=Path, default=STUDY)
    p.add_argument("--output-root", type=Path, default=RESULTS.parent / "short_static")
    p.add_argument("--score-only", action="store_true")
    args = p.parse_args()
    if len(args.clips) != len(set(args.clips)):
        p.error("duplicate clips")
    if args.score_only:
        score(args)
    else:
        spec_path = args.spec or DEFAULT_SPECS.get(args.method)
        if spec_path is None:
            p.error("supply the static full-write calibration using --spec")
        run(args, spec_path.resolve())
        subprocess.run([str(CPU_PYTHON), str(HERE / "short_static.py"), *sys.argv[1:], "--score-only"],
                       check=True, env=dict(os.environ, OPENBLAS_NUM_THREADS="1"))
