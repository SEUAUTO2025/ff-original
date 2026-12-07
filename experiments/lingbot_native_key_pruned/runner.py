"""Full-trajectory native-key KITTI inference. The scorer runs separately on CPU."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "evaluation/lingbot2_vs_abot_20261130"
RESULTS = ROOT / "outputs/lingbot_native_key_pruned/results"
WEIGHTS = ROOT / "weight/lingbot-map-v2-base-streaming"
SCENES = tuple(f"{i:02d}" for i in range(11))
sys.path.insert(0, str(ROOT / "baseline/lingbot-map-v2"))
from policy import POLICIES, result_directory, result_policy_name, select_keys


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def archived_native(identity):
    """Reuse only full native outputs from this exact checkpoint, input order and key schedule."""
    if identity["method"] != "native":
        return None
    archive = BASE / "results/kitti" / identity["scene"] / "lingbot2"
    info_path = archive / "inference.json"
    if not info_path.is_file():
        return None
    info = read(info_path)
    expected = dict(status="complete", model="lingbot2", dataset="kitti", scene=identity["scene"],
                    frames=identity["frames"], source_frames=identity["frames"], speed_only=False,
                    frame_list_sha256=identity["frame_list_sha256"])
    model = info.get("native", {})
    native_expected = dict(checkpoint_sha256=identity["checkpoint_sha256"], input_wh=[512, 288],
                           persistent_raw_ids=identity["persistent_raw_ids"], depth_enabled=True,
                           precision="BF16 backbone; FP32 Camera4 and DPT")
    if (any(info.get(k) != v for k, v in expected.items()) or
            any(model.get(k) != v for k, v in native_expected.items()) or "pruning_spec" in model):
        return None
    pose_path = archive / "poses_raw.npy"
    poses = np.load(pose_path, allow_pickle=False)
    if poses.shape != (identity["frames"], 4, 4) or poses.dtype != np.float32 or not np.isfinite(poses).all():
        raise ValueError(f"Invalid full native trajectory in {pose_path}")
    provenance = dict(source=str(archive), inference_sha256=file_hash(info_path), poses_sha256=file_hash(pose_path))
    return poses, model, provenance


def load(method, spec, device):
    import torch
    from lingbot_map2 import load_model

    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = load_model(WEIGHTS / "model_weights.pt", config=WEIGHTS / "config.json",
                       device=device, compile=True, depth=True)
    if method != "native":
        import runtime
        runtime.install(model, spec)
    return model


def run_scene(model, images, keys, folder, method):
    import torch

    poses = np.empty((len(images), 4, 4), dtype=np.float32)
    key_set = set(keys)
    covered = 0
    with torch.inference_mode(), model.create_stream(output_device=model.device) as stream:
        for i, path in enumerate(images):
            prediction = stream.online(path, persistent=i in key_set)
            if prediction is not None:
                batch = prediction["poses_c2w"].detach().float().cpu().numpy()
                if batch.shape != (i + 1 - covered, 4, 4) or not np.isfinite(batch).all():
                    raise ValueError(f"Incomplete or invalid pose output at raw frame {i}")
                for field in ("depth", "depth_conf"):
                    if prediction[field].shape[0] != len(batch):
                        raise ValueError(f"Incomplete {field} at raw frame {i}")
                poses[covered:i + 1] = batch
                covered = i + 1
            del prediction
            if (i + 1) % 250 == 0:
                save(folder / "progress.json", dict(status="running", frames=covered, total=len(images)))
                print(f"{folder.name}: {covered}/{len(images)}", flush=True)
        if covered != len(images) or stream.frame_count != len(keys):
            raise ValueError("Incomplete predictions or wrong committed-frame count")
        routing = dict(getattr(stream, "tracking_stats", {}))
        if method.startswith("static_b"):
            removed = int(method.removeprefix("static_b"))
            if (len(keys) != len(images) or len(stream.skip) * 2 != removed
                    or stream._paged.layers != 24 - removed // 2):
                raise ValueError("Static all-frame execution used an unexpected cache or pruning layout")
            routing = dict(key_arrivals=len(images), read_arrivals=0, prefix_removed_blocks=removed,
                           key_removed_blocks=removed, persistent_global_layers=stream._paged.layers)
        elif method != "native" and (
            routing["key_arrivals"] != len(keys) or routing["read_arrivals"] != len(images) - len(keys)
            or routing["key_removed_blocks"] != 0 or routing["ordinary_removed_blocks"] != int(method[1:])
            or routing["persistent_global_layers"] != 24
        ):
            raise ValueError(f"Unexpected layer routing: {routing}")
    return poses, routing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("native", "b18", "b20"), required=True)
    parser.add_argument("--scene", choices=SCENES, nargs="+", required=True)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-root", type=Path, default=RESULTS)
    parser.add_argument("--policy", choices=POLICIES, default="quarter",
                        help="key schedule; non-quarter runs use a separate per-policy folder")
    args = parser.parse_args()
    if bool(args.spec) != (args.method != "native"):
        parser.error("supply --spec exactly when using a pruned ordinary-frame model")
    if args.spec:
        spec = read(args.spec)
        if spec["blocks"] != int(args.method[1:]):
            parser.error("spec block count differs from --method")
        calibration = dict(spec_sha256=file_hash(args.spec), map_sha256=[file_hash(p) for p in spec["maps"]])
    else:
        calibration = None
    model = None
    for scene in args.scene:
        manifest = read(BASE / "data/kitti" / scene / "manifest.json")
        images = manifest["images"]
        count = len(images)
        if count != manifest["frames"]:
            raise ValueError("Input count differs from KITTI manifest")
        keys = select_keys(count, args.policy)
        identity = dict(dataset="kitti", scene=scene, method=args.method, frames=count,
                        frame_list_sha256=manifest["frame_list_sha256"], persistent_raw_ids=keys,
                        policy=result_policy_name(args.policy), calibration=calibration,
                        checkpoint_sha256=read(WEIGHTS / "config.json")["sha256"])
        folder = result_directory(args.output_root, args.policy) / args.method / scene
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            complete = folder / "inference.json"
            if complete.exists():
                info = read(complete)
                saved = np.load(folder / "poses_raw.npy", mmap_mode="r")
                if info["status"] != "complete" or any(info.get(k) != v for k, v in identity.items()) or saved.shape != (count, 4, 4):
                    raise ValueError(f"Mismatched completed run in {folder}")
                print(f"Already complete: {folder}", flush=True)
                continue
            save(folder / "progress.json", dict(status="running", frames=0, total=count))
            print(f"{args.method} KITTI {scene}: {count} input frames, {len(keys)} keys", flush=True)
            reused = archived_native(identity) if args.policy != "quarter" else None
            if reused is None:
                if model is None:
                    model = load(args.method, args.spec, args.device)
                if model.metadata["checkpoint_sha256"] != identity["checkpoint_sha256"]:
                    raise ValueError("Model checkpoint mismatch")
                poses, routing = run_scene(model, images, keys, folder, args.method)
                native_metadata = model.metadata
                provenance = None
            else:
                poses, native_metadata, provenance = reused
                routing = {}
                print(f"Reused same-schedule native poses from {provenance['source']}", flush=True)
            with (folder / "poses_raw.tmp").open("wb") as output:
                np.save(output, poses)
            (folder / "poses_raw.tmp").replace(folder / "poses_raw.npy")
            save(complete, dict(identity, status="complete", native=native_metadata, routing=routing,
                                reused_trajectory=provenance,
                                depth_computed=True, depth_archived=False, pose_convention="C2W"))
            save(folder / "progress.json", dict(status="complete", frames=count, total=count))
            print(f"Saved {folder}", flush=True)


if __name__ == "__main__":
    main()
