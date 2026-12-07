"""Do the positions matched by one native layer predict the best donor in later layers?"""

import json, csv
import numpy as np, torch
from offline_mix import rgb, src, out


def mdist(t, y):
    t = t.reshape(len(t), -1)
    y = y.reshape(len(y), -1)
    return np.maximum(
        ((t * t).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2 * t @ y.T) / t.shape[1], 0
    )


def donor(t, y, spat, ratio):
    d = mdist(t, y)
    # Spatial prior measured from median same-location source feature distance.
    return np.argmin(
        np.where(spat <= 6.5, d + ratio * np.median(np.diag(d)) * spat / 6.5, np.inf), 1
    )


def main():
    torch.set_num_threads(1)
    ids = np.linspace(0, 575, 32).round().astype(int)
    coords = np.c_[ids % 32, ids // 32]
    spat = np.linalg.norm(coords[:, None] - coords[None, :], axis=-1)
    ident = np.arange(len(ids))
    R = []
    for rec in json.loads((src / "protocol.json").read_text())["records"]:
        fname = next(
            p
            for p in (src / "samples").glob("0_*.pt")
            if torch.load(p, weights_only=False, map_location="cpu")["scene"] == rec["scene"]
        )
        v = (
            torch.load(fname, weights_only=False, map_location="cpu")["features"][:, :, 5:]
            .float()
            .permute(0, 2, 1, 3, 4)
            .numpy()
        )
        pics = rgb(rec)
        ts = rec["target_frames"]
        stats = {}
        for i in range(1, len(ts) - 1):
            w = (ts[i] - ts[i - 1]) / (ts[i + 1] - ts[i - 1])
            t = v[i, :, 1:]
            a = v[i - 1, :, 1:]
            b = v[i + 1, :, 1:]

            def metric(k, est, changed):
                er = ((est - t) ** 2).mean()
                pair = stats.setdefault(k, [0, 0])
                pair[0] += er
                pair[1] += changed

            base = (1 - w) * a + w * b
            metric("same_grid", base, 0)
            for mode, z in [
                ("rgb", pics),
                ("native_layer11", v[:, :, 0]),
                ("oracle_late", v[:, :, 1:]),
            ]:
                for reg in [0.5, 2.0]:
                    aa = donor(z[i], z[i - 1], spat, reg)
                    bb = donor(z[i], z[i + 1], spat, reg)
                    cand = (1 - w) * a[aa] + w * b[bb]
                    ch = 0.5 * (np.mean(aa != ident) + np.mean(bb != ident))
                    metric(mode + "_" + str(reg), cand, ch)
                    metric(mode + "_half_" + str(reg), 0.5 * (cand + base), ch)
        for name, (energy, ch) in stats.items():
            R.append(
                dict(
                    dataset=rec["dataset"],
                    seq=rec["scene"],
                    policy=name,
                    rms_vs_same=np.sqrt(energy / stats["same_grid"][0]),
                    changed_fraction=ch / (len(ts) - 2),
                )
            )
    with (out / "offline_correspondence.csv").open("w") as f:
        wr = csv.DictWriter(f, R[0])
        wr.writeheader()
        wr.writerows(R)
    for name in sorted(set(r["policy"] for r in R)):
        vals = [r for r in R if r["policy"] == name]
        print(
            name,
            round(np.mean([r["rms_vs_same"] for r in vals]), 4),
            round(np.mean([r["changed_fraction"] for r in vals]), 3),
        )


if __name__ == "__main__":
    main()
