"""Calibrate the last gap of a static pruned stream that commits every short-clip frame."""
import argparse
import fcntl
from pathlib import Path

import torch

from calibrate import BASE, OUT, ROOT, ROOT_B16, WEIGHTS, cal, read, relative_errors

DATASETS = {"waymo", "arkitscenes", "tartanair"}


def fit(budget, folder):
    stage = {18: 14, 20: 21}[budget]
    parent_path = ROOT_B16 if budget == 18 else OUT / "short_static/b18/spec.json"
    parent = read(parent_path)
    assert parent["blocks"] == budget - 2
    maps = [Path(p) for p in parent["maps"]]
    hashes = [cal.sha(p) for p in maps]
    expected = read(BASE / "state_calibration/dense/b16_ready.json")["sha256"] if budget == 18 else parent["map_sha256"]
    if hashes != expected:
        raise ValueError("Dense parent maps differ from their frozen digests")
    cuts = parent["cuts"] + [[stage, stage]]
    cfg = cal.protocol(folder, {budget: cuts})
    ckpt = read(WEIGHTS / "config.json")["sha256"]
    assert {r["dataset"] for r in cfg["records"]} == DATASETS and cfg["schedules"]["dense"] == 1
    # The retired B16-relocation trials collected full native exits for the same scenes.
    # Their student samples and fitted weights follow a different prefix and are not reused.
    teacher_dir = ROOT / f"outputs/lingbot_b16_relocation_stage{stage}/calibration"
    teacher_meta = read(teacher_dir / "protocol.json")
    for key in ("checkpoint_sha256", "original_sha256", "schedules", "sampled_tokens", "target_frames"):
        if teacher_meta[key] != read(folder/"protocol.json")[key]:
            raise ValueError(f"Different teacher sampling protocol: {key}")
    teacher_hash = cal.sha(teacher_dir / "protocol.json")
    teachers = []
    for i, record in enumerate(cfg["records"]):
        sample = teacher_dir / "dense/samples/teacher" / f"{i}.pt"
        sig = dict(protocol=teacher_hash, maps=[], prefix=[], boundaries=[stage+1], policy="dense",
                   scene=record["scene"], dataset=record["dataset"])
        teachers.append(cal.load_scene(sample, sig)[stage+1])
    prior = cal.ensure_prior([stage, stage])
    protocol_path = folder / "protocol.json"
    receipt_path = folder / "inputs.json"
    receipt = dict(protocol_sha256=cal.sha(protocol_path), parent_spec_sha256=cal.sha(parent_path),
                   parent_map_sha256=hashes, prior_sha256=cal.sha(prior), checkpoint_sha256=ckpt,
                   teacher_protocol=str(teacher_dir/"protocol.json"), teacher_protocol_sha256=teacher_hash,
                   teacher_sample_sha256=[cal.sha(teacher_dir/"dense/samples/teacher"/f"{i}.pt")
                                          for i in range(len(teachers))],
                   student="Static pruned dense parent for every arrival, including the eight initialization frames.",
                   teacher="Full native model for every arrival; every frame enters history.",
                   scenes=[dict(dataset=r["dataset"],scene=r["scene"],frames=r["frames"],targets=r["target"])
                           for r in cfg["records"]])
    if receipt_path.exists() and read(receipt_path) != receipt:
        raise ValueError("Dense calibration provenance changed")
    if not receipt_path.exists():
        cal.atomic_json(receipt_path, receipt)
    spec_path = folder / "spec.json"
    if spec_path.exists():
        spec = read(spec_path)
        assert spec["map_sha256"] == [cal.sha(Path(p)) for p in spec["maps"]]
        assert spec["calibration_inputs_sha256"] == cal.sha(receipt_path)
        if (folder/"leave_one_scene_out.json").exists():
            print("verified", spec_path, flush=True)
            return
    print("verified all six dense native teacher scenes", flush=True)
    from lingbot_map2 import load_model
    model = load_model(WEIGHTS/"model_weights.pt", config=WEIGHTS/"config.json", compile=False, depth=False)
    assert model.metadata["checkpoint_sha256"] == ckpt
    # Earlier stages cannot depend on the new stage's output. A dense static parent
    # therefore produces precisely the student entry that the deeper-pruned stream uses.
    students = cal.ensure_scenes(model, cfg, folder, "dense", parent["cuts"], maps, [stage])
    del model
    torch.cuda.empty_cache()
    pairs = [(cal.load_scene(sample, sig)[stage], target) for (sample, sig), target in zip(students, teachers, strict=True)]
    prior_weights = cal.typed(prior)
    mapped = folder / f"stage{stage}_typed.pt"
    cal.atomic_tensor(mapped, cal.fit_typed(pairs, prior_weights, cfg["ridge"]))
    checkpoint = dict(id=f"b{budget}_short_static_dense", blocks=budget, cuts=cuts, kind="typed",
                      method="short_static_dense_rollout_v1", maps=parent["maps"] + [str(mapped)],
                      map_sha256=hashes + [cal.sha(mapped)], checkpoint_sha256=ckpt,
                      calibration_protocol_sha256=cal.sha(protocol_path), calibration_inputs_sha256=cal.sha(receipt_path))
    cal.atomic_json(spec_path, checkpoint)
    print("ready", spec_path, flush=True)
    diagnostics = []
    for i, (record, pair) in enumerate(zip(cfg["records"], pairs, strict=True)):
        heldout = cal.fit_typed([p for j,p in enumerate(pairs) if i != j], prior_weights, cfg["ridge"])
        diagnostics.append(dict(dataset=record["dataset"], scene=record["scene"],
                                prior_special_patch=relative_errors(pair, prior_weights),
                                heldout_special_patch=relative_errors(pair, heldout)))
    cal.atomic_json(folder/"leave_one_scene_out.json", diagnostics)
    print("completed", spec_path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, choices=(18,20), required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = OUT / "short_static" / f"b{args.budget}"
    out.mkdir(parents=True, exist_ok=True)
    with (out/"fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit(args.budget, out)
