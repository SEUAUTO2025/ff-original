import csv, json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/write_value_round1/online"


def go():
    rows = []
    for sequence in ("kitti/03", "7scenes/office", "vbr/colosseo_train0_processed_aligned"):
        seq = OUT / sequence
        with np.load(seq / "age4_0/arrays.npz") as refuse:
            reference = refuse["poses"]
            d = refuse["depth"]
        scale = json.loads((seq / "age4_0/metrics.json").read_text())["native_scale"]
        for name in ("matchedlocal", "short"):
            with np.load(seq / (name + "_0") / "arrays.npz") as z:
                poses = z["poses"]
                deps = z["depth"]
                r = z["route"]
            first = int(np.flatnonzero(r == "compact")[0])
            for role in sorted(set(r)):
                valid = (r == role) & (np.arange(len(r)) > first)
                if not valid.any():
                    continue
                dif = (poses[valid, :3, 3] - reference[valid, :3, 3]) * scale
                pd = np.sqrt(np.mean(np.sum(dif**2, -1)))
                dp = 100 * np.mean(np.abs(deps[valid] - d[valid]) / d[valid])
                rows.append(
                    dict(
                        scene=sequence,
                        method=name,
                        role=role,
                        frames=int(valid.sum()),
                        pose_rms_vs_age4_m=float(pd),
                        depth_rel_vs_age4_percent=float(dp),
                    )
                )
    with (OUT / "persistence.csv").open("w") as fp:
        w = csv.DictWriter(fp, rows[0])
        w.writeheader()
        w.writerows(rows)
    print([r for r in rows if r["method"] == "short" and r["role"] == "write"])


if __name__ == "__main__":
    go()
