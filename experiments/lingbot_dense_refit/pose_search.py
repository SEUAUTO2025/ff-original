"""Choose a folded last-stage correction by downstream pose agreement outside KITTI."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/lingbot_dense_refit"
DATA = ROOT / "outputs/lingbot2_training_free/manifest.json"
BASE = ROOT / "outputs/lingbot2_pruning_limit_resume/specs/b16_01-01_05-10_12-12_typed_rollout_dense_v1.json"
WEIGHTS = ROOT / "weight/lingbot-map-v2-base-streaming"
SEARCH = OUT / "pose_search"
ARMS = ("local_half", "local_full", "native_half", "native_full")
METRICS = ("ate_m", "rpe_translation_m", "rpe_rotation_deg")


def read(path):
    return json.loads(path.read_text())


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def cases():
    records = read(DATA)["development"]
    selected = []
    for domain in ("waymo", "arkitscenes", "tartanair"):
        used = set()
        for r in records:
            if r["dataset"] != domain:
                continue
            group = r.get("environment", r["scene"])
            if group in used:
                continue
            used.add(group)
            selected.append((r, 1 if len(used) == 1 else 4))
            if len(used) == 2:
                break
    training = read(ROOT / "outputs/lingbot_prune_correction/state_refit/protocol.json")["records"]
    assert len(selected) == 6
    assert not ({(r["dataset"], r["scene"]) for r, _ in selected}
                & {(r["dataset"], r["scene"]) for r in training})
    assert all(r["frames"] == len(r["images"]) == 64 for r, _ in selected)
    return selected


def prepare_specs(local, native):
    import torch

    spec = read(BASE)
    weights = torch.load(spec["maps"][-1], weights_only=True, map_location="cpu")
    for direction, path in (("local", local), ("native", native)):
        target = torch.load(path, weights_only=True, map_location="cpu")
        for name, alpha in (("half", .5), ("full", 1.)):
            arm = f"{direction}_{name}"
            newmap = SEARCH / f"{arm}.pt"
            buffers = [torch.lerp(a, b, alpha) if alpha != 1 else b for a, b in zip(weights, target, strict=True)]
            assert len(buffers) == 2 and all(b.shape == (1024, 1024) and b.isfinite().all() for b in buffers)
            SEARCH.mkdir(parents=True, exist_ok=True)
            if newmap.exists():
                old = torch.load(newmap, weights_only=True, map_location="cpu")
                if not all(torch.equal(a, b) for a,b in zip(buffers, old, strict=True)):
                    raise ValueError(f"Changed candidate weights at {newmap}")
            else:
                torch.save(buffers, newmap)
            save_json(SEARCH / f"{arm}.json", dict(spec, maps=[*spec["maps"][:-1], str(newmap)],
                      id=spec["id"] + "_" + arm, method=spec["method"] + "_" + arm))


def trace(arms):
    import torch
    from lingbot_map2 import load_model
    from lingbot_map2.utils.load_fn import uniform_keyframe_ids

    sys.path.insert(0, str(ROOT / "evaluation/lingbot2_pruning_kitti"))
    from variant import install

    torch.set_num_threads(3)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_model(WEIGHTS / "model_weights.pt", config=WEIGHTS / "config.json", device="cuda",
                       depth=False, compile=False)
    native_factory = model.create_stream
    for arm in arms:
        digests = []
        if arm == "teacher":
            model.create_stream = native_factory
        else:
            path = BASE if arm == "baseline" else SEARCH / f"{arm}.json"
            spec = read(path)
            assert spec["cuts"] == read(BASE)["cuts"] and spec["maps"][:2] == read(BASE)["maps"][:2]
            digests = [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in spec["maps"]]
            install(model, path)
        for i, (r, interval) in enumerate(cases()):
            path = SEARCH / "traces" / arm / f"{i}.npz"
            keys = uniform_keyframe_ids(r["frames"], prefix=8, interval=interval)
            sig = json.dumps(dict(weights=digests, checkpoint=read(WEIGHTS / "config.json")["sha256"],
                                  images=r["images"], keys=keys, native=arm=="teacher"), sort_keys=True)
            signature = hashlib.sha256(sig.encode()).hexdigest()
            if path.exists():
                with np.load(path) as z:
                    assert str(z["signature"]) == signature and z["poses"].shape == (64, 4, 4)
                continue
            poses = []
            with torch.inference_mode(), model.create_stream(output_device="cuda") as stream:
                for j, image in enumerate(r["images"]):
                    result = stream.online(image, persistent=j in keys)
                    if result is not None:
                        poses.append(result["poses_c2w"].reshape(-1, 4, 4).float().cpu().numpy())
            values = np.concatenate(poses)
            assert values.shape == (64, 4, 4) and np.isfinite(values).all()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, signature=signature, poses=values)
            tmp.replace(path)
            print(arm, r["dataset"], r["scene"], flush=True)


def score():
    sys.path.insert(0, str(ROOT / "evaluation/lingbot2_vs_abot_20261130"))
    from score import pose_score

    rows = []
    for i, (r, interval) in enumerate(cases()):
        def load(arm):
            with np.load(SEARCH / "traces" / arm / f"{i}.npz") as z:
                return z["poses"]
        teacher = load("teacher")
        baseline = pose_score(load("baseline")[8:], teacher[8:])[0]
        for arm in ("baseline", *ARMS):
            pred = load(arm)
            m = pose_score(pred[8:], teacher[8:])[0]
            full, _, _, _, adjacent_t, adjacent_r = pose_score(pred, teacher)
            ratios = [m[k] / max(baseline[k], 1e-8) for k in METRICS]
            rows.append(dict(arm=arm, dataset=r["dataset"], scene=r["scene"], interval=interval,
                             teacher_metrics=m, ratios=ratios, objective=float(np.dot(ratios, [.5,.25,.25])),
                             full_clip_teacher_metrics=full, prefix_exit_edge_translation=float(adjacent_t[7]),
                             prefix_exit_edge_rotation_deg=float(adjacent_r[7])))
    scores = {arm: float(np.mean([r["objective"] for r in rows if r["arm"] == arm]))
              for arm in ("baseline", *ARMS)}
    challenger = min(ARMS, key=scores.get)
    selected = min(scores, key=scores.get)
    save_json(SEARCH / "selection.json", dict(scores=scores, rows=rows, selected=selected,
              challenger=challenger, evaluated_spec=str(SEARCH / f"{challenger}.json"),
              units="All translation diagnostics in this file are teacher trajectory units after Sim(3) alignment. Rotation is in degrees.",
              rule="Lowest six-scene equal-weight teacher agreement loss. Per scene, 0.50 ATE + 0.25 translational RPE + 0.25 rotational RPE, each divided by baseline on the same scene. Evaluate the best nonzero correction on KITTI even if baseline wins."))
    print(scores, "best trained candidate", challenger)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    specs = sub.add_parser("specs")
    specs.add_argument("--local", type=Path, required=True)
    specs.add_argument("--native", type=Path, required=True)
    runner = sub.add_parser("trace")
    runner.add_argument("arms", nargs="+", choices=("teacher", "baseline", *ARMS))
    sub.add_parser("score")
    args = p.parse_args()
    if args.cmd == "specs":
        prepare_specs(args.local, args.native)
    elif args.cmd == "trace":
        trace(args.arms)
    else:
        score()
