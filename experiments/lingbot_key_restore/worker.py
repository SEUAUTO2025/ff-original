"""Evaluate the keyframe-only stage restoration on a complete KITTI trajectory."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "evaluation/lingbot2_vs_abot_20261130"
OUT = ROOT / "outputs/lingbot_key_restore"
WEIGHTS = ROOT / "weight/lingbot-map-v2-base-streaming"
ARCHIVE = ROOT / "outputs/lingbot2_pruning_limit_resume"
B14 = "b14_01-01_05-10_typed_rollout_dense_v1"
B16 = "b16_01-01_05-10_12-12_typed_rollout_dense_v1"
sys.path.insert(0, str(BASE))
from infer import dump


def read(path):
    return json.loads(path.read_text())


def load():
    from lingbot_map2 import load_model

    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    return load_model(WEIGHTS / "model_weights.pt", config=WEIGHTS / "config.json",
                      device="cuda", compile=True, depth=True)


def install_method(model, method):
    if method == "hybrid":
        from runtime import install
        install(model)
    else:
        sys.path.insert(0, str(ROOT / "evaluation/lingbot2_pruning_kitti"))
        from variant import install
        install(model, ARCHIVE / "specs" / ((B14 if method == "b14" else B16) + ".json"))


def run(scene, output):
    from lingbot_map2.utils.load_fn import uniform_keyframe_ids

    manifest = read(BASE / "data/kitti" / scene / "manifest.json")
    count = manifest["frames"]
    paths = manifest["images"]
    assert count == len(paths)
    keys = uniform_keyframe_ids(count, prefix=8)
    key_set = set(keys)
    reference_dir = ARCHIVE / "results" / B14 / scene
    ref_meta = read(reference_dir / "inference.json")
    assert keys == ref_meta["native"]["persistent_raw_ids"]
    assert ref_meta["frame_list_sha256"] == manifest["frame_list_sha256"]
    reference = np.load(reference_dir / "poses_raw.npy")
    folder = output / scene
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "inference.json").is_file():
        raise FileExistsError(f"Already finished {folder}")
    model = load()
    install_method(model, "hybrid")
    assert model.metadata["checkpoint_sha256"] == ref_meta["native"]["checkpoint_sha256"]
    model.warmup(paths[:10], output_device="cuda")
    meta = dict(model.metadata, persistent_raw_ids=keys, input_wh=[512, 288],
                persistent_policy=ref_meta["native"]["persistent_policy"])
    poses = np.empty((count, 4, 4), dtype=np.float32)
    times = np.empty(count, dtype=np.float64)
    max_memory = 0
    covered = 0
    measure_end = min(count,512)
    with torch.inference_mode(), model.create_stream(output_device="cuda") as stream:
        for i, path in enumerate(paths):
            frame = model.prepare(path).to("cuda")
            torch.cuda.synchronize()
            if 64 <= i < measure_end:
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            prediction = stream.online(frame, persistent=i in key_set)
            torch.cuda.synchronize()
            times[i] = time.perf_counter() - start
            if 64 <= i < measure_end:
                max_memory = max(max_memory, torch.cuda.max_memory_allocated())
            if prediction is not None:
                batch = prediction["poses_c2w"].detach().float().cpu().numpy().reshape(-1, 4, 4)
                assert batch.shape[0] == i + 1 - covered and np.isfinite(batch).all()
                assert "depth" in prediction and "depth_conf" in prediction
                if i in key_set and i <= keys[10]:
                    np.testing.assert_allclose(batch, reference[covered:i+1], rtol=2e-5, atol=2e-5,
                                               err_msg=f"B14 keyframe replay mismatch at {scene}/{i}")
                poses[covered:i+1] = batch
                covered = i + 1
            del prediction, frame
            if (i+1)%250 == 0 or i+1 == count:
                dump(folder/"progress.json", dict(frame=i+1, total=count, status="running"))
                print(f"{scene} {i+1}/{count}", flush=True)
        assert stream.frame_count == len(keys) and covered == count
        counts = dict(stream.tracking_stats)
        assert counts["key_stage12_frames"] == len(keys)
        assert counts["ordinary_stage12_skips"] == count - len(keys)
    key_diff = np.abs(poses[keys]-reference[keys])
    if not np.isfinite(times).all() or not np.all(times>0):
        raise RuntimeError("Invalid timing samples")
    np.save(folder/"poses_raw.npy", poses)
    np.save(folder/"forward_seconds.npy", times)
    dump(folder/"efficiency.json", dict(peak_allocated_gib=max_memory/2**30,
         full_sequence_fps=count/times.sum(), fps=1/times[64:measure_end].mean(),
         gpu=torch.cuda.get_device_name(), timing="synchronized online forward with all heads, excluding image loading, GPU transfer and export"))
    dump(folder/"inference.json", dict(status="complete", model="lingbot2_key_restore",
         dataset="kitti", scene=scene, frames=count, source_frames=count, speed_only=False,
         native=meta, frame_list_sha256=manifest["frame_list_sha256"], routing=counts,
         archived_b14_key_pose_max_abs=float(key_diff.max()),
         archived_b14_key_poses_exact=int((key_diff==0).all(axis=(1,2)).sum())))
    dump(folder/"progress.json", dict(frame=count, total=count, status="complete"))
    print(f"{scene} key pose max absolute difference {float(key_diff.max()):g}", flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=["02","08","10"],required=True)
    parser.add_argument("--output",type=Path,default=OUT/"results")
    args=parser.parse_args()
    run(args.scene, args.output)
