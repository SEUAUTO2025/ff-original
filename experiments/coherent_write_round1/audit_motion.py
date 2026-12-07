"""Descriptive within-scene check of the same-frame advantage vs endpoint motion."""

from pathlib import Path
import json, csv
import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/write_value_round1/coherence"
rows = []
for seq in json.loads((BASE / "precommit.json").read_text())["sequences"]:
    ev = json.loads((BASE / (seq.replace("/", "-") + ".json")).read_text())
    manifest = json.loads(
        (ROOT / "evaluation/lingbot2_vs_abot_20261130/data" / seq / "manifest.json").read_text()
    )
    gt = np.load(manifest["gt"])
    for i in sorted(set((q["first"], q["second"]) for q in ev)):
        t1, t2 = i
        pose = np.linalg.solve(gt[t1], gt[t2])
        c = np.clip((np.trace(pose[:3, :3]) - 1) / 2, -1, 1)
        r = dict(
            seq=seq, t1=t1, t2=t2, dist=np.linalg.norm(pose[:3, 3]), angle=np.rad2deg(np.arccos(c))
        )
        for channel in ("depth", "translation", "rotation"):
            p = [q["metrics"][channel] for q in ev if (q["first"], q["second"]) == i]
            r[channel] = np.log(sum(a["split"] for a in p) / sum(a["coherent"] for a in p))
        rows.append(r)
with (BASE / "critique_motion_pairs.csv").open("w") as f:
    w = csv.DictWriter(f, rows[0])
    w.writeheader()
    w.writerows(rows)
scenes = list(dict.fromkeys(r["seq"] for r in rows))


def normalized(k, scene):
    a = rankdata([r[k] for r in rows if r["seq"] == scene])
    a -= a.mean()
    return a / max(np.linalg.norm(a), 1e-10)


rng = np.random.default_rng(669)
summary = {}
for k in ["dist", "angle"]:
    y = np.stack([normalized(k, t) for t in scenes])
    for m in ["depth", "translation", "rotation"]:
        x = np.stack([normalized(m, t) for t in scenes])
        cor = (x * y).sum(axis=1)
        perm = np.argsort(rng.random((20000, *y.shape)), axis=-1)
        xp = np.take_along_axis(y[None], perm, axis=-1)
        rand = (xp * x).sum(-1).mean(-1)
        p = (1 + np.sum(np.abs(rand) >= abs(cor.mean()))) / (1 + len(rand))
        print(k, m, round(cor.mean(), 3), round(p, 3), np.round(cor, 2))
        summary[k + "_" + m] = dict(
            rho_mean=float(cor.mean()), two_sided_permutation=p, scene=cor.tolist()
        )
(BASE / "critique_motion.json").write_text(json.dumps(summary, indent=2))
