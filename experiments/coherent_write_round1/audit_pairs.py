"""Secondary CPU-only audit of the archived equal-budget cross-layer interventions."""

import csv, json
from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parents[2] / "outputs/write_value_round1/coherence"
plan = json.loads((base / "precommit.json").read_text())
events = []
scenes = []
for seq in plan["sequences"]:
    rows = json.loads((base / (seq.replace("/", "-") + ".json")).read_text())
    for tag in ("depth", "translation", "rotation"):
        subset = []
        for r in rows:
            z = r["metrics"][tag]
            raw = z["raw"]
            e = raw["single0"]
            m, d, j, inter = [
                z[k] for k in ("middle_change", "deep_change", "joint_change", "interaction_norm")
            ]

            def projection(length, new):
                return (e * e + length * length - new * new) / (2 * e)

            x, y, v = [
                projection(k, raw[kk])
                for k, kk in ((m, "singleM"), (d, "singleD"), (j, "singleMD"))
            ]
            # Individual total lengths and projections onto the native target are known.
            # The unknown orthogonal length of (m+d) is constrained independently by
            # m_perp+d_perp and j_perp-i_perp. Intersect the two triangle intervals.
            norm = lambda a, b: np.sqrt(max(a * a - b * b, 0))
            ma, da, ja, ia = norm(m, x), norm(d, y), norm(j, v), norm(inter, v - x - y)
            hlo = max(abs(ma - da), abs(ja - ia))
            hhi = min(ma + da, ja + ia)
            assert hlo < hhi + 1e-8
            C = lambda h: np.clip((x * y + (h * h - ma * ma - da * da) / 2) / (m * d), -1, 1)
            cA, cB, sA, sB = [
                raw[key] for key in ("coherent_A", "coherent_B", "split_AB", "split_BA")
            ]
            subset.append(
                dict(
                    seq=seq,
                    h=r["horizon"],
                    a=r["first"],
                    b=r["second"],
                    channel=tag,
                    neither=raw["neither"],
                    cA=cA,
                    cB=cB,
                    sA=sA,
                    sB=sB,
                    strict=max(cA, cB) < min(sA, sB),
                    reverse_strict=min(cA, cB) > max(sA, sB),
                    meanwin=cA + cB < sA + sB,
                    older_wins=cA < cB,
                    anchor=e,
                    alongM=x,
                    alongD=y,
                    alongMD=v,
                    alongI=v - x - y,
                    cosM=x / m,
                    cosD=y / d,
                    cosMD=v / j,
                    cosI=(v - x - y) / inter,
                    cos_MD_lower=C(hlo),
                    cos_MD_upper=C(hhi),
                    N_before=raw["single0"],
                    N_after=raw["singleMD"],
                    additive_error_low=np.hypot(e - x - y, hlo),
                    additive_error_high=np.hypot(e - x - y, hhi),
                    actual_error=raw["singleMD"],
                    nonlinear_required=raw["singleMD"] + 1e-9 < np.hypot(e - x - y, hlo),
                    nonlinear_hurt=raw["singleMD"] > np.hypot(e - x - y, hhi) + 1e-9,
                )
            )
        events += subset
        a = lambda k: np.array([s[k] for s in subset])
        b = a("neither")
        c = 0.5 * (a("cA") + a("cB"))
        s = 0.5 * (a("sA") + a("sB"))
        e = a("anchor")
        scale = {
            "depth": 100.0,
            "translation": 100.0 * np.sqrt(3),
            "rotation": 180.0 / np.pi * np.sqrt(3),
        }[tag]
        row = dict(
            seq=seq,
            metric=tag,
            count=len(subset),
            abs0=b.mean() * scale,
            abs_coh=c.mean() * scale,
            abs_split=s.mean() * scale,
            ratio_coh0=c.sum() / b.sum(),
            ratio_split0=s.sum() / b.sum(),
            frac_wrong=(s > b).mean(),
            cohA=a("cA").sum() / b.sum(),
            cohB=a("cB").sum() / b.sum(),
            splitAB=a("sA").sum() / b.sum(),
            splitBA=a("sB").sum() / b.sum(),
            strict=a("strict").mean(),
            reverse_strict=a("reverse_strict").mean(),
            meanwin=a("meanwin").mean(),
            older=a("older_wins").mean(),
            additive_lo_ratio=a("additive_error_low").sum() / a("actual_error").sum(),
            additive_hi_ratio=a("additive_error_high").sum() / a("actual_error").sum(),
            nonlinear_required=a("nonlinear_required").mean(),
            nonlinear_hurt=a("nonlinear_hurt").mean(),
            certain_agree=(a("cos_MD_lower") > 0).mean(),
            certain_disagree=(a("cos_MD_upper") < 0).mean(),
            median_lower=np.median(a("cos_MD_lower")),
            median_upper=np.median(a("cos_MD_upper")),
        )
        for name in ("M", "D", "MD", "I"):
            row["proj_" + name] = (a("along" + name) * e).sum() / (e * e).sum()
            row["cos_" + name] = np.median(a("cos" + name))
        scenes.append(row)
for name, rows in [("critique_events", events), ("critique_scenes", scenes)]:
    with (base / (name + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
totals = {}
for k in ("depth", "translation", "rotation"):
    grp = [s for s in scenes if s["metric"] == k]
    s = lambda key: np.array([e[key] for e in grp])
    totals[k] = {}
    for name in grp[0]:
        if name in ("seq", "metric", "count"):
            continue
        vals = s(name)
        totals[k][name] = float(
            np.exp(np.log(vals).mean())
            if name in ("ratio_coh0", "ratio_split0", "cohA", "cohB", "splitAB", "splitBA")
            else np.mean(vals)
        )
    print(
        k,
        {
            e: round(totals[k][e], 3)
            for e in [
                "ratio_coh0",
                "ratio_split0",
                "abs0",
                "abs_coh",
                "abs_split",
                "meanwin",
                "strict",
                "reverse_strict",
                "frac_wrong",
                "older",
                "proj_M",
                "proj_D",
                "proj_MD",
                "proj_I",
                "certain_agree",
                "certain_disagree",
                "median_lower",
                "median_upper",
                "cos_M",
                "cos_D",
                "cos_MD",
            ]
        },
    )
(base / "critique_summary.json").write_text(json.dumps(totals, indent=2))
