"""Sequential typed gap calibration on paired dense or sparse teacher/student histories."""

import argparse
import fcntl
import hashlib
import json
import sys
from pathlib import Path

import torch

from layout import OLD, OUT as OLD_EVAL, ROOT

ORIGINAL_LAYOUTS = {
    12: [[1, 1], [5, 5], [7, 10]],
    14: [[1, 1], [5, 10]],
    16: [[1, 1], [5, 10], [12, 12]],
}
CUTS = {**ORIGINAL_LAYOUTS, 18: [[5, 10], [13, 13], [15, 15], [21, 21]]}
OUT = ROOT / "outputs/lingbot2_pruning_limit_resume/state_calibration"
SOURCE = ROOT / "outputs/lingbot_prune_correction/state_refit/protocol.json"
CHANNELS = 1024
SAMPLE_SHAPE = (32, 69, CHANNELS)
sys.path.insert(0, str(ROOT / "acc-research/experiments/lingbot2_training_free"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def atomic_tensor(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pt.tmp")
    torch.save(value, temp)
    temp.replace(path)


def prefix_name(cuts):
    return "_".join(f"{a:02d}-{b:02d}" for a, b in cuts)


def calibration_group(budget):
    # The original budgets share a frozen protocol hash, teacher exits and prefix maps.
    if budget in ORIGINAL_LAYOUTS:
        return OUT, ORIGINAL_LAYOUTS
    return OUT / f"b{budget}", {budget: CUTS[budget]}


def prior_path(a, b):
    name = f"{a:02d}_{b:02d}_typed.pt"
    existing = OLD / "maps" / name
    return existing if existing.exists() else OLD_EVAL / "fit/maps" / name


def map_paths(budget, policy):
    cuts = CUTS[budget]
    folder, _ = calibration_group(budget)
    if policy not in ("dense", "sparse"):
        raise ValueError(policy)
    return [str(prior_path(*cuts[0]))] + [
        str(folder / policy / "maps" / (prefix_name(cuts[:j+1]) + ".pt")) for j in range(1, len(cuts))
    ]


def typed(path):
    maps = torch.load(path, map_location="cpu", weights_only=True)
    if len(maps) != 2 or any(m.shape != (CHANNELS, CHANNELS) or m.dtype != torch.float32
                            or not torch.isfinite(m).all() for m in maps):
        raise ValueError(f"Invalid typed maps: {path}")
    return maps


def ensure_prior(cut):
    path = prior_path(*cut)
    if not path.exists():
        import campaign

        # Reuse the official independent prior, including its original data and validation lambdas.
        folder = OLD_EVAL / "fit"
        assert (folder / "features").resolve() == (OLD / "features").resolve()
        prev = campaign.OUT
        try:
            campaign.OUT = folder
            data = json.loads((OLD / "manifest.json").read_text())
            campaign.Fitter(data).fit(*cut, "typed")
        finally:
            campaign.OUT = prev
    typed(path)
    return path


def protocol(folder, layouts):
    from lingbot_map2.utils.load_fn import uniform_keyframe_ids

    cfg = json.loads(SOURCE.read_text())
    assert cfg["schedules"] == {"dense": 1, "sparse": 4} and cfg["ridge"] == .03 and cfg["patch_samples"] == 64
    records = cfg["records"]
    assert len(records) == len({(r["dataset"], r["scene"]) for r in records}) == 6
    old_manifest = json.loads((OLD / "manifest.json").read_text())
    train = {(r["dataset"], r["scene"]) for r in old_manifest["calibration"]}
    excluded = set(map(tuple, old_manifest["ridge_holdout_scenes"]))
    for stage in ("screen", "development", "long_validation"):
        excluded.update((r["dataset"], r["scene"]) for r in old_manifest[stage])
    for r in records:
        assert (r["dataset"], r["scene"]) in train - excluded
        assert len(r["images"]) == r["frames"] and len(set(r["target"])) == len(r["target"]) == 32
        assert min(r["target"]) >= 8 and max(r["target"]) < r["frames"]
        assert all(Path(p).is_file() for p in r["images"])
        for interval in cfg["schedules"].values():
            keys = uniform_keyframe_ids(r["frames"], prefix=8, interval=interval)
            assert keys == list(range(8)) + list(range(8, r["frames"], interval))
    weights_dir = ROOT / "weight/lingbot-map-v2-base-streaming"
    released = json.loads((weights_dir / "config.json").read_text())
    assert released["sha256"] == (weights_dir / "SHA256SUMS").read_text().split()[0]
    assert (weights_dir / "model_weights.pt").is_file()
    meta = dict(version=1, original_protocol=str(SOURCE), original_sha256=sha(SOURCE),
                checkpoint_sha256=released["sha256"],
                layouts={str(k): v for k, v in layouts.items()}, schedules=cfg["schedules"],
                target_frames=192, sampled_tokens="5 special + 64 uniformly spaced patch positions",
                ridge=cfg["ridge"], weighting="equal scenes; separate special and patch regression",
                first_gap="original typed prior frozen", later_gaps="student entry after all earlier calibrated gaps "
                "versus native teacher exit at the same frame and commit schedule")
    path = folder / "protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != meta:
            raise RuntimeError("Frozen calibration protocol changed; refusing to mix weights or samples")
    else:
        atomic_json(path, meta)
    return cfg


def capture(model, record, interval, previous_cuts, previous_weights, boundaries):
    from campaign_stream import PrunedStream
    from lingbot_map2.utils.load_fn import uniform_keyframe_ids

    model.pruning_skip = {s for a, b in previous_cuts for s in range(a, b+1)}
    model.pruning_maps = {b: [w.to(model.device) for w in typed(path)]
                          for (_, b), path in zip(previous_cuts, previous_weights, strict=True)}
    if any(t != 0 and t-1 in model.pruning_skip for t in boundaries):
        raise ValueError("Capture boundary immediately follows a removed layer and has no callback")
    targets = record["target"]
    chosen = set(targets)
    keys = set(uniform_keyframe_ids(record["frames"], prefix=8, interval=interval))
    ids = torch.cat((torch.arange(5), torch.linspace(5, 580, 64).long())).to(model.device)
    output = {t: {} for t in boundaries}

    def keep(t, tokens):
        if t in output:
            assert tokens.shape == (1, 1, 581, CHANNELS)
            output[t][frame_id] = tokens[0, 0].index_select(0, ids).detach().float().cpu()

    stream = PrunedStream(model, output_device="cuda")
    model._stream = stream
    try:
        for frame_id in sorted(i for i in keys | chosen if i <= max(chosen)):
            model.pruning_capture = keep if frame_id in chosen else None
            stream.online(record["images"][frame_id], persistent=frame_id in keys)
    finally:
        model.pruning_capture = None
        stream.close()
    return {t: torch.stack([values[i] for i in targets]) for t, values in output.items()}


def load_scene(path, provenance):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle["provenance"] != provenance:
        raise ValueError(f"Scene replay provenance mismatch: {path}")
    features = bundle["features"]
    assert sorted(features) == sorted(provenance["boundaries"])
    assert all(t.shape == SAMPLE_SHAPE and torch.isfinite(t).all() for t in features.values())
    return features


def ensure_scenes(model, cfg, folder, policy, prefix, maps, boundaries):
    label = prefix_name(prefix) if prefix else "teacher"
    dest = folder / policy / "samples" / label
    files = []
    provenance = dict(protocol=sha(folder / "protocol.json"), maps=[sha(Path(p)) for p in maps],
                      prefix=prefix, boundaries=boundaries, policy=policy)
    for i, r in enumerate(cfg["records"]):
        path = dest / f"{i}.pt"
        signature = dict(provenance, scene=r["scene"], dataset=r["dataset"])
        if not path.exists():
            with torch.inference_mode():
                values = capture(model, r, cfg["schedules"][policy], prefix, maps, boundaries)
            atomic_tensor(path, dict(provenance=signature, features=values))
            print("captured", policy, label, i+1, "/6", flush=True)
        load_scene(path, signature)
        files.append((path, signature))
    return files


def fit_typed(pairs, priors, regularization=.03):
    """Independent ridge updates toward the old matrices; each scene has equal total weight."""
    n = priors[0].shape[0]
    grads = [torch.zeros((n, n), dtype=torch.float64) for _ in priors]
    grams = [torch.zeros_like(g) for g in grads]
    priors = [w.double() for w in priors]
    count = 0
    for x, y in pairs:
        for j, s in enumerate((slice(0, 5), slice(5, None))):
            xx = x[:, s].reshape(-1, n).double()
            yy = y[:, s].reshape(-1, n).double()
            grams[j].addmm_(xx.T, xx, alpha=1/len(xx))
            grads[j].addmm_(xx.T, yy-xx@priors[j], alpha=1/len(xx))
        count += 1
    assert count > 0
    result = []
    for g, rhs, w in zip(grams, grads, priors, strict=True):
        lam = regularization * g.diagonal().mean()
        g.diagonal().add_(lam)
        corrected = (w + torch.linalg.solve(g, rhs)).float().contiguous()
        assert torch.isfinite(corrected).all()
        result.append(corrected)
    return result


def fit(budget, policy):
    paths = list(map(Path, map_paths(budget, policy)))
    folder, layouts = calibration_group(budget)
    folder.mkdir(parents=True, exist_ok=True)
    with (OUT / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cfg = protocol(folder, layouts)
        cuts = CUTS[budget]
        torch.set_num_threads(4)
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        for cut in cuts:
            ensure_prior(cut)
        model = None
        teacher = None
        for j, (start, end) in enumerate(cuts[1:], start=1):
            path = paths[j]
            prior = prior_path(start, end)
            info = dict(policy=policy, prefix=cuts[:j+1], input_after_stage=start-1, target_after_stage=end,
                        original_protocol=sha(folder/"protocol.json"), prior_sha256=sha(prior),
                        preceding_maps_sha256=[sha(p) for p in paths[:j]])
            record = path.with_suffix(".json")
            if path.exists() and record.exists():
                cached = json.loads(record.read_text())
                if cached != dict(info, map_sha256=sha(path)):
                    raise ValueError(f"Previously fitted correction changed: {path}")
                typed(path)
                continue
            if model is None:
                from lingbot_map2 import load_model
                weights = ROOT / "weight/lingbot-map-v2-base-streaming"
                model = load_model(weights/"model_weights.pt", config=weights/"config.json", device="cuda",
                                   compile=False, depth=False)
                assert model.config.sliding_window == 64 and model.config.scale_frames == 8
            if teacher is None:
                # All requested exits from one teacher rollout per scene, shared across budgets.
                exits = sorted({b + 1 for layout in layouts.values() for _, b in layout[1:]})
                teacher = ensure_scenes(model, cfg, folder, policy, [], [], exits)
            student = ensure_scenes(model, cfg, folder, policy, cuts[:j], paths[:j], [start])
            pairs = ((load_scene(px, sx)[start], load_scene(py, sy)[end+1])
                     for (px, sx), (py, sy) in zip(student, teacher, strict=True))
            atomic_tensor(path, fit_typed(pairs, typed(prior), cfg["ridge"]))
            atomic_json(record, dict(info, map_sha256=sha(path)))
            print("calibrated", policy, prefix_name(cuts[:j+1]), flush=True)
        results = list(map(str, paths))
        atomic_json(folder / policy / f"b{budget}_ready.json",
                    dict(cuts=cuts, policy=policy, maps=results, sha256=[sha(p) for p in paths], targets=192))
        return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=int, choices=CUTS)
    parser.add_argument("--policy", choices=["dense", "sparse"])
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        checked = set()
        for budget in ([args.budget] if args.budget is not None else CUTS):
            cuts = CUTS[budget]
            folder, layouts = calibration_group(budget)
            if folder not in checked:
                folder.mkdir(parents=True, exist_ok=True)
                with (OUT / "fit.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    cfg = protocol(folder, layouts)
                checked.add(folder)
            for a, b in cuts:
                path = prior_path(a, b)
                if path.exists():
                    typed(path)
                else:
                    feature_dir = OLD_EVAL / "fit/features"
                    examples = json.loads((OLD/"manifest.json").read_text())["calibration"]
                    assert all((feature_dir/f"{i:03}.pt").is_file() for i in range(len(examples)))
            print("calibration defaults", budget, cuts, [(k, len(map_paths(budget,k))) for k in cfg["schedules"]])
        print("six disjoint source scenes; 192 target frames; 64 patches + five special tokens")
    elif args.budget is None or args.policy is None:
        parser.error("--budget and --policy are required for fitting")
    else:
        print(json.dumps(fit(args.budget, args.policy)))


if __name__ == "__main__":
    main()
