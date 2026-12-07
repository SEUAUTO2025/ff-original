"""Describe the transfer of each of the 48 single-block perturbations."""
import csv
import json
from statistics import mean, median

import numpy as np
from scipy.stats import spearmanr

from select_layouts import CONFIRM, DEVELOP, OUT, persisted, read_tables, scene_risk


def main():
    pool = json.loads((OUT / "pair_selection.json").read_text())["pool"]
    rows = {
        i: {"block": i, "type": "frame" if i % 2 else "global", "in_pool": i in pool}
        for i in range(1, 49)
    }
    for label, scenes in (("dev", DEVELOP), ("confirm", CONFIRM)):
        data = read_tables(OUT, scenes, {"native", "single"})
        for block, row in rows.items():
            scene_values = []
            for scene in scenes:
                v = scene_risk(data, scene, (block,))
                row[scene] = v
                scene_values.append(v)
            row[label] = mean(scene_values)

    with (OUT / "single_depth_profile.csv").open("w") as f:
        writer = csv.DictWriter(f, next(iter(rows.values())).keys())
        writer.writeheader()
        writer.writerows(rows.values())
    summary = {}
    for label, blocks in (
        ("all", list(rows)), ("early_half", list(range(1, 25))),
        ("late_half", list(range(25, 49))), ("candidate_pool", pool)
    ):
        summary[label] = {
            "blocks": len(blocks),
            "rank_rho": float(spearmanr(*[[rows[i][split] for i in blocks] for split in ("dev", "confirm")]).statistic),
            **{split + "_median": median(rows[i][split] for i in blocks) for split in ("dev", "confirm")},
        }
    for split in ("dev", "confirm"):
        by_type = [sorted(range(i, 49, 2), key=lambda b: (rows[b][split], b))[:5] for i in (1, 2)]
        summary[split + "_bottom_ten_balanced"] = sorted(b for group in by_type for b in group)
    persisted(OUT / "single_depth_profile.json", summary)
    return rows


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.5, 3.8), layout="constrained")
    x = list(rows)
    for split, color, marker, text in (("dev", "#286d9b", "o", "Development (4 clips)"),
                                      ("confirm", "#d16d34", "s", "Confirmation (6 clips)")):
        ax.plot(x, [rows[b][split] for b in x], marker=marker, color=color,
                ms=3.7, lw=1.2, label=text, alpha=.87)
    ax.set_yscale("symlog", linthresh=.03)
    ax.set_xticks([1, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48])
    ax.set(xlabel="Physical block (odd: frame, even: global)", ylabel="Geometric risk of one skip")
    ax.grid(axis="y", alpha=.23)
    ax.legend(frameon=False)
    for position in ("right", "top"):
        ax.spines[position].set_visible(False)
    fig.savefig(OUT / "single_depth_profile.png", dpi=180)
    plt.close(fig)


def plot_block8():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ("Office", "Fire", "KITTI 09", "VBR Diag", "Chess", "Red Kitchen",
             "Pumpkin", "KITTI 07", "KITTI 00", "VBR Colosseo")
    with (OUT / "per_frame.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["arm"] in ("b08","b09")]
    fig, ax = plt.subplots(figsize=(10, 4.1), layout="constrained")
    ax.axhline(0, color=".55", lw=.8)
    values = {}
    for i,(s, label) in enumerate(zip((*DEVELOP, *CONFIRM), names)):
        values[s] = {}
        for delta,b,color in ((-.14,8,"#c8662d"),(.14,9,"#306783")):
            y = np.array([float(r["gt_key_rot_deg_delta"]) for r in rows
                          if r["scene"] == s and r["arm"] == f"b{b:02d}"])
            assert len(y)==24
            xx = i + delta + np.linspace(-.06,.06,len(y))
            ax.scatter(xx, y, s=11, color=color, alpha=.6, edgecolors="none",
                       label=f"Skip block {b}" if i==0 else None)
            ax.plot([i+delta-.08,i+delta+.08], [np.median(y)]*2, color=color, lw=2)
            values[s][str(b)] = dict(median=float(np.median(y)), mean=float(y.mean()),
                                     above20=int((y>20).sum()), maximum=float(y.max()))
    ax.set(xticks=range(len(names)),xticklabels=names,
           ylabel="Increase in relative rotation error (degrees)")
    ax.tick_params(axis="x",rotation=24)
    ax.set_yscale("symlog", linthresh=.4)
    ax.axvline(3.5,ls=":",c=".65",lw=1)
    ax.grid(axis="y",alpha=.2)
    ax.legend(frameon=False)
    for position in ("right","top"):
        ax.spines[position].set_visible(False)
    fig.savefig(OUT / "block8_rotation.png", dpi=180)
    plt.close(fig)
    persisted(OUT / "block8_rotation.json", values)


if __name__ == "__main__":
    plot(main())
    plot_block8()
