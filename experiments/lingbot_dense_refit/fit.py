"""Fit mergeable rank-limited updates to the fixed dense B16 stage-12 maps.

The two targets are the native teacher exit and the B14 student's exact stage-12
exit under its own history.  Both use the same B14 stage-12 input.  This is local
feature fitting; geometric quality must be measured separately after rollout.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "outputs/lingbot2_pruning_limit_resume"
DEFAULT_SPEC = ARCHIVE / "specs/b16_01-01_05-10_12-12_typed_rollout_dense_v1.json"
DEFAULT_NATIVE = ARCHIVE / "state_calibration/dense/samples/teacher"
CUTS = [[1, 1], [5, 10], [12, 12]]
ROLES = (("special", slice(0, 5)), ("patch", slice(5, None)))
CHANNELS = 1024


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_tensor(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temp)
    temp.replace(path)


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def load_maps(path):
    maps = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(maps, (list, tuple)) or len(maps) != 2:
        raise ValueError(f"Expected two typed maps: {path}")
    for matrix in maps:
        if (matrix.shape != (CHANNELS, CHANNELS) or matrix.dtype != torch.float32
                or not torch.isfinite(matrix).all()):
            raise ValueError(f"Invalid map tensor: {path}")
    return [matrix.contiguous() for matrix in maps]


def index_samples(folder, boundaries, expected_prefix, expected_maps, expected_protocol):
    """Validate the calibration cache without assuming matching file numbering."""
    result = {}
    for path in sorted(Path(folder).glob("*.pt")):
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        provenance = bundle["provenance"]
        features = bundle["features"]
        if (provenance["policy"] != "dense" or provenance["prefix"] != expected_prefix
                or provenance["maps"] != expected_maps
                or provenance["protocol"] != expected_protocol):
            raise ValueError(f"Wrong rollout or frozen prefix: {path}")
        if not set(boundaries).issubset(provenance["boundaries"]):
            raise ValueError(f"Missing capture boundary in provenance: {path}")
        for boundary in boundaries:
            tensor = features[boundary]
            if (tensor.shape != (32, 69, CHANNELS) or not tensor.is_floating_point()
                    or not torch.isfinite(tensor).all()):
                raise ValueError(f"Invalid boundary {boundary} samples: {path}")
        key = (provenance["dataset"], provenance["scene"])
        if key in result:
            raise ValueError(f"Repeated scene {key}: {path}")
        result[key] = path
    if not result:
        raise ValueError(f"No sample files in {folder}")
    return result


def reduced_rank_ridge(gram, rhs, rank, regularization):
    """Minimize tr(D' G D)-2 tr(D' R)+lambda ||D||², rank(D)<=rank.

    With LL'=G+lambda I, truncate the SVD of L^-1 R and unwhiten on
    the left.  Truncating the ordinary unconstrained ridge map instead
    would optimize a different objective when the input is anisotropic.
    """
    if gram.ndim != 2 or gram.shape[0] != gram.shape[1]:
        raise ValueError("gram must be square")
    if rhs.ndim != 2 or rhs.shape[0] != gram.shape[0]:
        raise ValueError("rhs input dimension must match gram")
    if not 1 <= rank <= min(rhs.shape) or regularization <= 0:
        raise ValueError("rank must fit the dimensions and ridge must be positive")
    gram, rhs = gram.double(), rhs.double()
    if not torch.isfinite(gram).all() or not torch.isfinite(rhs).all():
        raise ValueError("Nonfinite fitting statistics")
    gram = (gram + gram.T) * 0.5
    scale = gram.diagonal().mean()
    if scale <= 0:
        raise ValueError("Degenerate all-zero input features")
    lam = regularization * scale
    regularized = gram.clone()
    regularized.diagonal().add_(lam)
    chol = torch.linalg.cholesky(regularized)
    whitened = torch.linalg.solve_triangular(chol, rhs, upper=False)
    u, singular, vh = torch.linalg.svd(whitened, full_matrices=False)
    left = torch.linalg.solve_triangular(chol.T, u[:, :rank], upper=True)
    left = left * singular[:rank]
    right = vh[:rank]
    delta = left @ right
    if not torch.isfinite(delta).all():
        raise ValueError("Nonfinite fitted increment")
    # Exact zero is a feasible update, so the regularized objective cannot rise.
    gain = float(2 * (delta * rhs).sum() - (delta * (regularized @ delta)).sum())
    if gain < -1e-8 * max(1.0, float((delta * rhs).abs().sum())):
        raise RuntimeError("Reduced-rank update increased its training objective")
    return dict(delta=delta.float().contiguous(),
                factors=(left.float().contiguous(), right.float().contiguous()),
                ridge_lambda=float(lam), regularized_gain=gain,
                retained_whitened_energy=float(singular[:rank].square().sum()
                    / singular.square().sum().clamp_min(torch.finfo(singular.dtype).tiny)))


def collect_statistics(local, native, bases):
    """Give every scene equal weight, independently for the two token roles."""
    grams = [torch.zeros_like(w, dtype=torch.float64) for w in bases]
    targets = {
        name: [dict(rhs=torch.zeros_like(w, dtype=torch.float64), error=0.0, update=0.0)
               for w in bases] for name in ("local", "native")
    }
    count = len(local)
    for key, path in sorted(local.items()):
        features = torch.load(path, map_location="cpu", weights_only=True)["features"]
        teacher = torch.load(native[key], map_location="cpu", weights_only=True)["features"][13]
        x, ys = features[12], {"local": features[13], "native": teacher}
        for role, (_, section) in enumerate(ROLES):
            xx = x[:, section].reshape(-1, CHANNELS).double()
            weight = 1.0 / (count * len(xx))
            grams[role].addmm_(xx.T, xx, alpha=weight)
            old_prediction = xx @ bases[role].double()
            for name, target in ys.items():
                yy = target[:, section].reshape_as(xx).double()
                error = yy - old_prediction
                stats = targets[name][role]
                stats["rhs"].addmm_(xx.T, error, alpha=weight)
                stats["error"] += weight * float(error.square().sum())
                stats["update"] += weight * float((yy - xx).square().sum())
        print("statistics", key[0], key[1], flush=True)
    return grams, targets


def diagnostics(grams, targets, updates, scale):
    """Training feature error, including cross-target checks for both candidates."""
    rows = {}
    candidates = {"base": [torch.zeros_like(g) for g in grams]}
    candidates.update({name: [scale * v["delta"].double() for v in values]
                       for name, values in updates.items()})
    for target_name, stats in targets.items():
        rows[target_name] = {}
        for candidate, deltas in candidates.items():
            metrics = {}
            for (role, _), gram, stat, delta in zip(ROLES, grams, stats, deltas, strict=True):
                error = (stat["error"] - 2 * float((delta * stat["rhs"]).sum())
                         + float((delta * (gram @ delta)).sum()))
                # Cancellation may produce a tiny negative number at a perfect fit.
                if error < -1e-8 * max(stat["error"], 1.0):
                    raise RuntimeError("Negative fitted feature error")
                metrics[role] = dict(mse=max(error, 0.0) / CHANNELS,
                                     target_update_mse=stat["update"] / CHANNELS)
            metrics["native_token_weighted_mse"] = (
                5 * metrics["special"]["mse"] + 576 * metrics["patch"]["mse"]) / 581
            rows[target_name][candidate] = metrics
    return rows


def fit(args):
    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    spec = json.loads(args.spec.read_text())
    if spec["cuts"] != CUTS or spec["blocks"] != 16 or spec["kind"] != "typed":
        raise ValueError("This experiment only supports the fixed stage-12 dense B16 layout")
    if spec.get("method") != "rollout_dense_v1" or len(spec["maps"]) != 3:
        raise ValueError("Expected the three-map dense rollout baseline")
    prefix_hashes = [sha(p) for p in spec["maps"][:2]]
    protocol_hash = sha(ARCHIVE / "state_calibration/protocol.json")
    base_path = args.base_map or Path(spec["maps"][2])
    bases = load_maps(base_path)
    local = index_samples(args.samples, [12, 13], CUTS[:2], prefix_hashes, protocol_hash)
    native = index_samples(args.native_samples, [13], [], [], protocol_hash)
    if set(local) != set(native):
        raise ValueError("Local and native caches must contain exactly the same scenes")
    if len(local) != 6:
        raise ValueError("The frozen protocol requires six source scenes")
    args.output.mkdir(parents=True, exist_ok=True)
    output_names = ("increments.pt", "base.pt", "local.pt", "native.pt", "report.json")
    if any((args.output / name).exists() for name in output_names) and not args.overwrite:
        raise FileExistsError("Output files already exist; choose a new --output or pass --overwrite")
    grams, targets = collect_statistics(local, native, bases)
    updates = {
        name: [reduced_rank_ridge(g, s["rhs"], args.rank, args.ridge)
               for g, s in zip(grams, stats, strict=True)]
        for name, stats in targets.items()
    }
    bundle = dict(version=1, rank=args.rank, ridge=args.ridge,
                  base=bases, base_sha256=sha(base_path),
                  local=[v["delta"] for v in updates["local"]],
                  native=[v["delta"] for v in updates["native"]],
                  factors={name: [v["factors"] for v in values]
                           for name, values in updates.items()})
    atomic_tensor(args.output / "increments.pt", bundle)
    atomic_tensor(args.output / "base.pt", bases)
    for name, values in updates.items():
        # Deployment sees exactly the existing two dense maps, with no new operator.
        fused = [(base.double() + args.scale * value["delta"].double()).float().contiguous()
                 for base, value in zip(bases, values, strict=True)]
        if not all(torch.isfinite(matrix).all() for matrix in fused):
            raise ValueError("Nonfinite fused map; check --scale")
        atomic_tensor(args.output / f"{name}.pt", fused)
    report = dict(
        version=1, cuts=CUTS, stage=12, rank=args.rank, ridge=args.ridge, scale=args.scale,
        spec=str(args.spec.resolve()), spec_sha256=sha(args.spec),
        base_map=str(base_path.resolve()), base_sha256=sha(base_path),
        prefix_map_sha256=prefix_hashes, protocol_sha256=protocol_hash,
        samples=[dict(dataset=k[0], scene=k[1], local=str(local[k].resolve()),
                      local_sha256=sha(local[k]), native=str(native[k].resolve()),
                      native_sha256=sha(native[k])) for k in sorted(local)],
        targets=dict(local="B14 exact stage-12 exit under its own dense history",
                     native="native teacher stage-12 exit under its dense history"),
        weighting="equal scenes; independent special (5) and sampled patch (64) fits",
        formula="Delta = L^-T [SVD_rank(L^-1 R)]; L L^T = G + lambda I; "
                "R = mean_scene X^T (Y-X W0)/N; lambda = ridge * mean(diag(G))",
        fit={name: [{k: v for k, v in value.items() if k not in ("delta", "factors")}
                    for value in values] for name, values in updates.items()},
        training_feature_diagnostics=diagnostics(grams, targets, updates, args.scale),
        outputs={name: dict(path=str((args.output / name).resolve()), sha256=sha(args.output / name))
                 for name in output_names if name != "report.json"},
        limitations="These are training feature diagnostics, not held-out geometry scores. "
                    "The existing base prior may have seen these scenes. Low-rank increments "
                    "are fused into the existing dense maps and do not change inference FLOPs.",
    )
    atomic_json(args.output / "report.json", report)
    print(json.dumps(dict(output=str(args.output.resolve()), rank=args.rank,
                          scale=args.scale, scenes=len(local)), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True,
                        help="Directory of B14 dense caches with boundaries 12 and 13")
    parser.add_argument("--native-samples", type=Path, default=DEFAULT_NATIVE)
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--base-map", type=Path,
                        help="Optional prior override; otherwise use the spec's stage-12 map")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--ridge", type=float, default=0.03)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.rank <= CHANNELS or args.ridge <= 0 or args.threads < 1:
        parser.error("rank must be in [1,1024], ridge positive, and threads at least one")
    if not torch.isfinite(torch.tensor([args.ridge, args.scale], dtype=torch.float64)).all():
        parser.error("ridge and scale must be finite")
    fit(args)


if __name__ == "__main__":
    main()
