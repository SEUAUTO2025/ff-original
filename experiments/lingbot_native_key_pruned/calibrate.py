"""Fit a read-only stage map against a native teacher using the selected keyframe history."""
import argparse
import fcntl
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "evaluation/lingbot2_pruning_kitti"))
sys.path.insert(0, str(ROOT / "baseline/lingbot-map-v2"))
import calibrate_state as cal
from policy import POLICIES, select_keys
from long_sources import load_records as load_long_records, long_targets, read_cost
from runtime import install

DATA = ROOT / "outputs/lingbot_prune_correction/state_refit/protocol.json"
BASE = ROOT / "outputs/lingbot2_pruning_limit_resume"
OUT = ROOT / "outputs/lingbot_native_key_pruned/calibration"
ROOT_B16 = BASE / "specs/b16_01-01_05-10_12-12_typed_rollout_dense_v1.json"
WEIGHTS = ROOT / "weight/lingbot-map-v2-base-streaming"


def read(path):
    return json.loads(path.read_text())


def calibration_dir(budget, policy, domain="proxy"):
    if policy not in POLICIES:
        raise ValueError(f"Unknown keyframe policy {policy}")
    if domain == "long":
        return OUT / "long" / policy / f"b{budget}"
    if domain != "proxy":
        raise ValueError(f"Unknown calibration domain {domain}")
    base = OUT if policy == "quarter" else OUT / policy
    return base / f"b{budget}"


def select_targets(record, keys):
    available = set(range(8, record["frames"])) - set(keys)
    if len(available) < 32:
        raise ValueError(f"{record['dataset']}/{record['scene']} has {len(available)} ordinary frames; "
                         "calibration needs 32 distinct read targets per scene")
    targets = set()
    # Preserve already-eligible source target IDs, then replace collisions locally.
    for i in record["target"]:
        if i in available:
            targets.add(i)
    for i in record["target"]:
        if i not in available:
            targets.add(min(available - targets, key=lambda x: (abs(x - i), x)))
    assert len(targets) == 32
    return sorted(targets)


@torch.inference_mode()
def scene_pair(model, record, keys, targets, stage):
    positions = torch.cat((torch.arange(5), torch.linspace(5, 580, 64).long())).to(model.device)
    selected = set(targets)
    key_set = set(keys)
    pairs = ([], [])
    with model.create_stream(output_device="cuda") as stream:
        pruned = set(stream.skip)
        for i in sorted(x for x in selected | key_set if x <= targets[-1]):
            frame = model.prepare(record["images"][i])
            if i in key_set:
                stream.online(frame, persistent=True)
                continue
            for destination, skip, boundary in ((pairs[0], pruned, stage), (pairs[1], set(), stage + 1)):
                def capture(layer, tokens):
                    if layer == boundary:
                        destination.append(tokens[0,0].index_select(0, positions).float().cpu())
                stream.skip = skip
                model.pruning_capture = capture
                try:
                    stream.online(frame, persistent=False)
                finally:
                    model.pruning_capture = None
            stream.skip = pruned
        assert stream.frame_count == sum(i <= targets[-1] for i in keys)
    data = tuple(torch.stack(rows) for rows in pairs)
    assert all(t.shape == cal.SAMPLE_SHAPE and torch.isfinite(t).all() for t in data)
    return data


def relative_errors(pair, maps):
    x, y = pair
    values = []
    for weights, subset in zip(maps, (slice(0, 5), slice(5, None)), strict=True):
        obs = y[:, subset]
        values.append(float(torch.linalg.vector_norm(x[:, subset] @ weights - obs) / torch.linalg.vector_norm(obs)))
    return values


def other_calibrations(budget, policy, protocol, domain):
    """Compare numerical inputs; scene plans below contain the full ordered key and target IDs."""
    # bind the maps by their individual digests: two matching parents can have different spec labels.
    descriptive = {"scenes", "policy", "history", "parent_sha256"}
    signature = {k:v for k,v in protocol.items() if k not in descriptive}
    for alternative in POLICIES:
        if alternative == policy:
            continue
        source = calibration_dir(budget, alternative, domain)
        if not (source / "protocol.json").is_file():
            continue
        old = read(source / "protocol.json")
        if old["history"] not in (
                "All 24 native stages on quarter-budget keys; both read probes roll back.",
                "All 24 native stages on selected keys; both read probes roll back."):
            continue
        if {k:v for k,v in old.items() if k not in descriptive} == signature:
            yield source, old


def copy_atomic(source, destination):
    temp = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copyfile(source, temp)
    temp.replace(destination)


def calibrate(budget, policy, folder, domain="proxy", plan_only=False):
    parent_path = ROOT_B16 if budget == 18 else calibration_dir(18, policy, domain) / "spec.json"
    parent = read(parent_path)
    assert parent["blocks"] == budget - 2
    stage = {18: 14, 20: 21}[budget]
    assert stage > parent["cuts"][-1][1] + 1
    cfg = read(DATA)
    assert cfg["ridge"] == .03 and cfg["patch_samples"] == 64
    long_sources = []
    if domain == "long":
        cfg["records"], long_sources = load_long_records(cfg["records"])
    old = read(cal.OLD / "manifest.json")
    train = {(r["dataset"], r["scene"]) for r in old["calibration"]}
    excluded = set(map(tuple, old["ridge_holdout_scenes"]))
    for phase in ("screen", "development", "long_validation"):
        excluded.update((r["dataset"], r["scene"]) for r in old[phase])
    previous = [Path(p) for p in parent["maps"]]
    hashes = [cal.sha(p) for p in previous]
    expected = read(BASE / "state_calibration/dense/b16_ready.json")["sha256"] if budget == 18 else parent["map_sha256"]
    assert hashes == expected
    prior_path = cal.ensure_prior([stage,stage])
    planned = []
    for record in cfg["records"]:
        if record["dataset"] == "kitti" or (record["dataset"], record["scene"]) not in train - excluded:
            raise ValueError("Calibration scene overlaps evaluation")
        keys = select_keys(record["frames"], policy)
        targets = long_targets(record["frames"], keys) if domain == "long" else select_targets(record, keys)
        planned.append(dict(dataset=record["dataset"], scene=record["scene"], frames=record["frames"],
                            key_ids=keys, target_ids=targets))
    assert len(planned) == len({(s["dataset"], s["scene"]) for s in planned}) == 6
    ckpt = read(WEIGHTS / "config.json")["sha256"]
    protocol = dict(budget=budget, source_sha256=cal.sha(DATA), parent_sha256=cal.sha(parent_path),
                    parent_maps_sha256=hashes, prior_sha256=cal.sha(prior_path), checkpoint_sha256=ckpt,
                    cuts=parent["cuts"] + [[stage,stage]], ridge=cfg["ridge"], scenes=planned,
                    targets_per_scene=32, sampled_tokens="5 special plus 64 uniformly spaced patch locations",
                    history="All 24 native stages on quarter-budget keys; both read probes roll back.",
                    fit="Separate special and patch regression, equal scene weights, ridge toward typed prior.")
    if policy != "quarter":
        protocol.update(policy=policy, history="All 24 native stages on selected keys; both read probes roll back.")
    if domain == "long":
        protocol.update(domain="long", source_manifests=long_sources,
                        source_sha256=hashlib.sha256(json.dumps(long_sources, sort_keys=True).encode()).hexdigest(),
                        target_selector="32 equally spaced quantiles of actual ordinary arrivals in each complete sequence")
    if plan_only:
        print(json.dumps([read_cost(plan) for plan in planned], indent=2))
        return
    protocol_path = folder / "protocol.json"
    if protocol_path.exists() and read(protocol_path) != protocol:
        raise ValueError("Existing calibration uses different provenance")
    if not protocol_path.exists():
        cal.atomic_json(protocol_path, protocol)
    protocol_hash = cal.sha(protocol_path)
    mapped = folder / f"stage{stage}_typed.pt"
    method = f"native_key_{policy}_read_ridge_v1"
    spec = dict(id=f"b{budget}_native_key_{policy}_read", blocks=budget, cuts=protocol["cuts"],
                kind="typed", method=method, maps=parent["maps"]+[str(mapped)], checkpoint_sha256=ckpt,
                calibration_protocol_sha256=protocol_hash)
    if domain == "long":
        spec.update(id=f"b{budget}_native_key_{policy}_long_read", calibration_domain="long")
    spec_path = folder / "spec.json"
    if spec_path.exists():
        current = read(spec_path)
        assert all(current[k] == v for k, v in spec.items())
        assert current["map_sha256"] == hashes + [cal.sha(mapped)]
        if (folder / "leave_one_scene_out.json").exists():
            print("verified existing", spec_path, flush=True)
            return
    compatible = list(other_calibrations(budget, policy, protocol, domain))
    for source, old in compatible:
        source_spec = source / "spec.json"
        diagnostics = source / "leave_one_scene_out.json"
        if old["scenes"] != planned or not source_spec.is_file() or not diagnostics.is_file():
            continue
        origin = read(source_spec)
        weights = Path(origin["maps"][-1])
        if (origin["calibration_protocol_sha256"] != cal.sha(source / "protocol.json") or
                origin["map_sha256"] != hashes + [cal.sha(weights)] or origin["cuts"] != protocol["cuts"]):
            raise ValueError(f"Invalid reusable calibration: {source}")
        copy_atomic(weights, mapped)
        copy_atomic(diagnostics, folder / diagnostics.name)
        cal.atomic_json(spec_path, dict(spec, map_sha256=hashes+[cal.sha(mapped)],
                      reused_spec=str(source_spec), reused_spec_sha256=cal.sha(source_spec)))
        print("verified identical calibration schedules and reused", source_spec, flush=True)
        return
    pairs = []
    model = None
    for i, (record, plan) in enumerate(zip(cfg["records"], planned, strict=True)):
        sample_path = folder / f"samples_{i}.pt"
        sample_protocol = protocol_hash
        if not sample_path.is_file():
            for source, old in compatible:
                candidate = source / sample_path.name
                if len(old["scenes"]) > i and old["scenes"][i] == plan and candidate.is_file():
                    sample_path = candidate
                    sample_protocol = cal.sha(source / "protocol.json")
                    print("reusing matched frame IDs and tensors", sample_path, flush=True)
                    break
        if sample_path.is_file():
            blob = torch.load(sample_path, map_location="cpu", weights_only=True)
            if blob["protocol"] != sample_protocol:
                raise ValueError(f"Unexpected sample provenance: {sample_path}")
            pair = blob["pair"]
            if len(pair) != 2 or any(t.shape != cal.SAMPLE_SHAPE or t.dtype != torch.float32
                                     or not torch.isfinite(t).all() for t in pair):
                raise ValueError(f"Invalid stored teacher/student tensors: {sample_path}")
        else:
            if model is None:
                from lingbot_map2 import load_model
                model = load_model(WEIGHTS / "model_weights.pt", config=WEIGHTS / "config.json", device="cuda",
                                   compile=False, depth=False)
                assert model.metadata["checkpoint_sha256"] == ckpt
                install(model, parent_path)
            pair = scene_pair(model, record, plan["key_ids"], plan["target_ids"], stage)
            cal.atomic_tensor(sample_path, dict(protocol=protocol_hash, pair=pair))
        pairs.append(pair)
        print("captured", i + 1, "/ 6", record["dataset"], record["scene"], flush=True)
    if model is not None:
        del model
        torch.cuda.empty_cache()
    prior = cal.typed(prior_path)
    fitted = cal.fit_typed(pairs, prior, cfg["ridge"])
    cal.atomic_tensor(mapped, fitted)
    cal.atomic_json(spec_path, dict(spec, map_sha256=hashes+[cal.sha(mapped)]))
    print("ready", spec_path, flush=True)
    # Check the newly learned update on separately held-out scenes without selecting hyperparameters.
    diagnostics = []
    for i, (pair, record) in enumerate(zip(pairs, planned, strict=True)):
        loo = cal.fit_typed([p for j,p in enumerate(pairs) if j != i], prior, cfg["ridge"])
        diagnostics.append(dict(dataset=record["dataset"], scene=record["scene"],
                                prior_special_patch=relative_errors(pair, prior),
                                heldout_special_patch=relative_errors(pair, loo)))
    cal.atomic_json(folder/"leave_one_scene_out.json", diagnostics)
    print("finished scene-held-out read residuals", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, choices=(18,20), required=True)
    parser.add_argument("--policy", choices=POLICIES, default="quarter")
    parser.add_argument("--domain", choices=("proxy", "long"), default="proxy")
    parser.add_argument("--plan-only", action="store_true", help="validate calibration inputs and print read costs on CPU")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    folder = calibration_dir(args.budget, args.policy, args.domain)
    if args.plan_only:
        calibrate(args.budget, args.policy, folder, args.domain, plan_only=True)
    else:
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "fit.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            calibrate(args.budget, args.policy, folder, args.domain)
