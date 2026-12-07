"""Capture the original stage-12 transform on the calibrated B14 dense stream.

Only stages 1 and 5..10 are removed. Stage 12 executes normally, producing the
local input/output pair at boundaries 12 and 13. Every arrival is committed.
The sampled entry is checked byte-for-byte against the existing B14 rollout,
so fitting a new final compensation uses the actual original B16 input state.
This writes only the explicitly selected new output directory, never old runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "baseline/lingbot-map-v2"
LEGACY = ROOT / "evaluation/lingbot2_pruning_kitti"
sys.path.insert(0, str(BASELINE))
sys.path.insert(0, str(LEGACY))
import calibrate_state as cal

ARCHIVE = ROOT / "outputs/lingbot2_pruning_limit_resume/state_calibration"
PREFIX = [[1, 1], [5, 10]]
BOUNDARIES = [12, 13]


def read(path):
    return json.loads(Path(path).read_text())


def tensor_sha(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/lingbot_dense_refit/b14_samples")
    parser.add_argument("--scene-indices", type=int, nargs="+", help="Subset of the frozen six calibration scenes")
    parser.add_argument("--plan-only", action="store_true", help="Validate source maps/cache/protocol on CPU; no writes or CUDA")
    return parser.parse_args()


def prepare(args):
    protocol_file = ARCHIVE / "protocol.json"
    protocol = read(protocol_file)
    source_file = Path(protocol["original_protocol"])
    if cal.sha(source_file) != protocol["original_sha256"]:
        raise ValueError("The frozen calibration source protocol changed")
    source = read(source_file)
    ready = read(ARCHIVE / "dense/b14_ready.json")
    if ready["cuts"] != PREFIX or ready["policy"] != "dense":
        raise ValueError("Expected the original calibrated B14 prefix 01-01_05-10")
    maps = [Path(path) for path in ready["maps"]]
    if [cal.sha(path) for path in maps] != ready["sha256"]:
        raise ValueError("Frozen B14 prefix map hashes changed")
    for path in maps:
        cal.typed(path)
    if source["schedules"]["dense"] != 1 or source["patch_samples"] != 64:
        raise ValueError("This capture requires the original dense/64-patch protocol")
    indices = list(range(len(source["records"]))) if args.scene_indices is None else args.scene_indices
    if len(set(indices)) != len(indices) or any(i < 0 or i >= len(source["records"]) for i in indices):
        raise ValueError("Scene indices must be unique and within the frozen protocol")
    signature_base = dict(protocol=cal.sha(protocol_file), maps=ready["sha256"], prefix=PREFIX,
                          boundaries=BOUNDARIES, policy="dense")
    cases = []
    for index in indices:
        record = source["records"][index]
        if len(record["target"]) != 32 or min(record["target"]) < 8:
            raise ValueError("Unexpected frozen target indices")
        if any(not Path(path).is_file() for path in record["images"][:max(record["target"]) + 1]):
            raise FileNotFoundError(f"Missing images for calibration scene {index}")
        signature = dict(signature_base, scene=record["scene"], dataset=record["dataset"])
        old_signature = dict(signature, boundaries=[12])
        old_path = ARCHIVE / "dense/samples/01-01_05-10" / f"{index}.pt"
        original = cal.load_scene(old_path, old_signature)[12]
        cases.append(dict(index=index, record=record, signature=signature, original=original,
                          original_path=old_path, original_sha256=cal.sha(old_path)))
    plan = dict(schema_version=1, purpose="B14 same-stream local stage12 target for the original static B16 layout",
                student_layout=[[1, 1], [5, 10], [12, 12]], rollout_layout=PREFIX,
                persistent_policy="every input frame, including every target", native_resolution=[288, 512],
                prefix_frames=8, sliding_window=64, boundaries=BOUNDARIES,
                output_shape_per_boundary=[32, 69, 1024], targets="5 special + 64 uniform image patches",
                source_protocol=str(source_file), source_sha256=cal.sha(source_file),
                archive_protocol=str(protocol_file), archive_protocol_sha256=cal.sha(protocol_file),
                maps=list(map(str, maps)), maps_sha256=ready["sha256"],
                checkpoint_sha256=protocol["checkpoint_sha256"],
                code_sha256={"collect_b14.py": cal.sha(Path(__file__)),
                             "calibrate_state.py": cal.sha(LEGACY / "calibrate_state.py"),
                             "campaign_stream.py": cal.sha(ROOT / "acc-research/experiments/lingbot2_training_free/campaign_stream.py")},
                scenes=[dict(index=case["index"], dataset=case["record"]["dataset"], scene=case["record"]["scene"],
                             frames=case["record"]["frames"], target_frame_ids=case["record"]["target"],
                             reused_entry_path=str(case["original_path"]), reused_entry_sha256=case["original_sha256"])
                        for case in cases])
    return cases, maps, plan


def main(args=None):
    args = parse_args() if args is None else args
    torch.set_num_threads(4)
    cases, maps, plan = prepare(args)
    if args.plan_only:
        print(json.dumps(plan, indent=2), flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("B14 native rollout collection requires CUDA")
    args.output.mkdir(parents=True, exist_ok=True)
    plan_path = args.output / "collection.json"
    if plan_path.exists() and read(plan_path) != plan:
        raise ValueError("Output directory already contains a different collection plan")
    cal.atomic_json(plan_path, plan)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = None
    summary = []
    for case in cases:
        destination = args.output / f"{case['index']}.pt"
        if destination.exists():
            features = cal.load_scene(destination, case["signature"])
        else:
            if model is None:
                from lingbot_map2 import load_model
                folder = ROOT / "weight/lingbot-map-v2-base-streaming"
                model = load_model(folder / "model_weights.pt", config=folder / "config.json",
                                   device="cuda", compile=False, depth=False)
                if model.config.scale_frames != 8 or model.config.sliding_window != 64:
                    raise ValueError("Native model state geometry differs from the frozen protocol")
                if model.metadata["checkpoint_sha256"] != plan["checkpoint_sha256"]:
                    raise ValueError("Native checkpoint differs from the frozen calibration")
            with torch.inference_mode():
                features = cal.capture(model, case["record"], 1, PREFIX, maps, BOUNDARIES)
        if not torch.equal(features[12], case["original"]):
            gap = float((features[12] - case["original"]).abs().max())
            raise RuntimeError(f"Scene {case['index']}: B14 entry changed from archived rollout, max abs {gap}")
        for boundary in BOUNDARIES:
            if tuple(features[boundary].shape) != (32, 69, 1024) or not torch.isfinite(features[boundary]).all():
                raise ValueError("Unexpected or nonfinite captured boundary")
        audit = dict(entry_matches_archived_dense_rollout_exactly=True,
                     entry_tensor_sha256=tensor_sha(features[12]), exit_tensor_sha256=tensor_sha(features[13]),
                     original_entry_file=str(case["original_path"]), original_entry_sha256=case["original_sha256"],
                     frame_ids=case["record"]["target"],
                     token_ids=torch.cat((torch.arange(5), torch.linspace(5, 580, 64).long())).tolist(),
                     output_target="B14 native stage12 exit on B14's own dense persistent history; not full teacher exit")
        if not destination.exists():
            cal.atomic_tensor(destination, dict(provenance=case["signature"], features=features, audit=audit))
        summary.append(dict(index=case["index"], path=str(destination), dataset=case["record"]["dataset"],
                            scene=case["record"]["scene"], entry_exact=True, sha256=cal.sha(destination)))
        cal.atomic_json(args.output / "status.json", dict(status="collecting", completed=summary, expected=len(cases)))
        print(json.dumps(summary[-1]), flush=True)
    cal.atomic_json(args.output / "status.json", dict(status="complete", completed=summary, expected=len(cases)))


if __name__ == "__main__":
    main()
