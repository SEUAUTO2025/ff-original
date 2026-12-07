import importlib.util, json, csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/write_value_round1/bracket"
spec = importlib.util.spec_from_file_location(
    "motion_score_bracket", ROOT / "experiments/motion_writer_round1/score.py"
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
for folder in OUT.glob("*/*"):
    if folder.is_dir() and folder.parent.name != "paired" and folder.name.startswith("7scenes-"):
        m.score_scene(folder)
m.DEST = OUT
m.tables()
rows = []
for folder in OUT.glob("*/*"):
    if not folder.is_dir() or not (folder / "age4.npz").exists():
        continue
    with np.load(folder / "age4.npz") as b:
        P = b["poses"]
        D = b["depth"]
    native = folder / "native_matched.npz"
    if native.exists():
        with np.load(native) as n:
            NP = n["poses"]
            ND = n["depth"]
    else:
        NP = ND = None
    scale = json.loads((folder / "age4.json").read_text())["native_scale"]
    for f in folder.glob("*_events.json"):
        mode = f.stem.removesuffix("_events")
        events = np.asarray(json.loads(f.read_text())["events"])
        if not len(events):
            continue
        first = events[0, 1]
        with np.load(folder / (mode + ".npz")) as a:
            pose = a["poses"]
            depth = a["depth"]
            acts = a["actions"]
        raw = np.arange(len(acts))
        after = raw > first
        full = np.isin(acts, ["write", "failed_cheap_native", "refresh", "fallback"])
        first_native = np.zeros_like(after)
        for right in np.unique(events[:, 1]):
            ids = np.flatnonzero((raw > right) & full)
            if len(ids):
                first_native[ids[0]] = True
        for role, valid in [
            ("all_after", after),
            ("full_after", after & full),
            ("first_full_after_each_repair", first_native),
            ("before_or_endpoint", ~after),
        ]:
            if not valid.any():
                continue
            dp = scale * (pose[valid, :3, 3] - P[valid, :3, 3])
            dr = float(np.mean(abs(depth[valid] - D[valid]) / D[valid]) * 100)
            rows.append(
                dict(
                    split=folder.parent.name,
                    seq=folder.name,
                    policy=mode,
                    role=role,
                    N=int(valid.sum()),
                    first_repair=int(first),
                    position_vs_age4_m=np.sqrt(np.mean((dp * dp).sum(1))),
                    depth_vs_age4_pct=dr,
                    position_vs_native_matched_m=scale
                    * np.sqrt(np.mean(np.sum((pose[valid, :3, 3] - NP[valid, :3, 3]) ** 2, axis=1)))
                    if NP is not None
                    else None,
                    depth_vs_native_matched_pct=100
                    * np.mean(abs(depth[valid] - ND[valid]) / ND[valid])
                    if ND is not None
                    else None,
                )
            )
if rows:
    with (OUT / "after_repair.csv").open("w") as fp:
        w = csv.DictWriter(fp, rows[0])
        w.writeheader()
        w.writerows(rows)
# Optimize the causal diagnosis against native_matched, whose current-output
# rule matches all interventions, unlike Age4. Both errors have fixed gauge.
for field, unit in [("position_vs_native_matched_m", "m"), ("depth_vs_native_matched_pct", "pct")]:
    controls = []
    for key in set((r["split"], r["seq"], r["role"]) for r in rows):
        group = {r["policy"]: r for r in rows if (r["split"], r["seq"], r["role"]) == key}
        if not {"nospatial", "oracle_all", "oracle_patch"} <= set(group):
            continue
        e0 = group["nospatial"][field]
        if e0 is None or e0 <= 0:
            continue
        controls.append(
            dict(
                split=key[0],
                sequence=key[1],
                role=key[2],
                quantity=field,
                no_spatial=e0,
                delayed_true_patch=group["oracle_patch"][field],
                delayed_true_all=group["oracle_all"][field],
                residual_fraction_after_exact_patch=group["oracle_patch"][field] / e0,
                residual_fraction_after_exact_all=group["oracle_all"][field] / e0,
                **{
                    f"{k}_fraction": group[k][field] / e0
                    for k in ("delayedA", "delayedB")
                    if k in group
                },
            )
        )
    if controls:
        with (OUT / ("delayed_oracle_residual_" + unit + ".csv")).open("w") as fp:
            w = csv.DictWriter(fp, controls[0])
            w.writeheader()
            w.writerows(sorted(controls, key=lambda r: (r["split"], r["sequence"], r["role"])))
