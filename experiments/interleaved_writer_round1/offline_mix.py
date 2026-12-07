"""Predict the change along an endpoint V secant using only observed RGB; CPU."""

from pathlib import Path
import json, sys, csv
import numpy as np
import torch
from torch.nn.functional import avg_pool2d

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "baseline/lingbot-map-v2"))
from lingbot_map2.utils.load_fn import load_images

src = root / "outputs/lingbot_prune_streaming/write_v"
out = root / "outputs/write_value_round1/interleaved"


def rgb(r):
    x = load_images([r["images"][t] for t in r["target_frames"]]).reshape(-1, 3, 288, 512)
    x = (
        avg_pool2d(x, 4)
        .reshape(-1, 3, 18, 4, 32, 4)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(len(x), 576, -1)
    )
    ids = torch.linspace(0, 575, 32).round().long()
    return x[:, ids].numpy()


def design(a, t, b, w):
    d = b - a
    ta = t - a
    tb = t - b
    aa = np.mean(ta**2, axis=-1)
    bb = np.mean(tb**2, axis=-1)
    ab = np.mean(d * d, axis=-1)
    photo = np.clip((np.mean(ta * d, axis=-1) + 0.004 * w) / (ab + 0.004), 0, 1)
    soft = (aa + 0.001 * w) / (aa + bb + 0.001)
    texture = np.std(t.reshape(len(t), 3, 16), axis=-1).mean(1)
    return np.stack(
        [
            np.ones_like(aa),
            np.full_like(aa, w),
            photo - w,
            soft - w,
            aa,
            bb,
            ab,
            texture,
            (photo - w) * texture,
        ],
        axis=-1,
    ), photo


def collect():
    records = json.loads((src / "protocol.json").read_text())["records"]
    res = []
    for rec in records:
        paths = [p for p in (src / "samples").glob("0_*.pt") if rec["scene"] in p.name]
        if len(paths) != 1:
            paths = [
                p
                for p in (src / "samples").glob("0_*.pt")
                if torch.load(p, map_location="cpu", weights_only=False)["scene"] == rec["scene"]
            ]
        v = (
            torch.load(paths[0], map_location="cpu", weights_only=False)["features"][:, :, 5:]
            .float()
            .permute(0, 2, 1, 3, 4)
            .numpy()
        )
        images = rgb(rec)
        times = rec["target_frames"]
        l = []
        for i in range(1, len(times) - 1):
            w = (times[i] - times[i - 1]) / (times[i + 1] - times[i - 1])
            X, photo = design(images[i - 1], images[i], images[i + 1], w)
            Xm, _ = design(images[i - 1], images[(i + 7) % len(times)], images[i + 1], w)
            delta = v[i + 1] - v[i - 1]
            target = v[i] - v[i - 1]
            power = (delta * delta).mean(-1)
            cross = (target * delta).mean(-1)
            energy = (target * target).mean(-1)
            l.append((X, Xm, np.full(len(X), w), photo, power, cross, energy))
        res.append((rec["dataset"], rec["scene"], *[np.concatenate(x) for x in zip(*l)]))
    return res


def main():
    torch.set_num_threads(1)
    data = collect()
    rows = []
    for val, (ds, seq, x, xm, w, photo, p, c, e) in enumerate(data):
        xt = []
        yt = []
        wt = []
        for i, (_, _, xi, _, wi, _, pi, ci, ei) in enumerate(data):
            if i == val:
                continue
            # One independent scene contributes the same fraction of regression.
            ps = pi.mean((1, 2))
            cs = ci.mean((1, 2))
            xt.append(xi)
            yt.append(cs / ps.clip(1e-8) - wi)
            wt.append(ps / ps.sum())
        X = np.concatenate(xt)
        Y = np.concatenate(yt)
        W = np.concatenate(wt)
        G = X.T @ (X * W[:, None])
        h = X.T @ (Y * W)
        reg = 0.04 * np.diag(np.diag(G).clip(0.001))
        coef = np.linalg.solve(G + reg, h)
        pred = dict(
            temporal=w,
            photometric=photo,
            fit=(w + x @ coef).clip(0, 1),
            shuffle=(w + xm @ coef).clip(0, 1),
            best_patch=(c.mean((1, 2)) / p.mean((1, 2)).clip(1e-9)).clip(0, 1),
            best_head=(c / p.clip(1e-9)).clip(0, 1),
            uniform_half=np.full_like(w, 0.5),
        )
        ref = 0
        for k, weight in pred.items():
            if weight.ndim == 1:
                weight = weight[:, None, None]
            loss = np.mean(e - 2 * weight * c + weight * weight * p)
            if k == "temporal":
                ref = loss
            rows.append(
                dict(
                    dataset=ds,
                    scene=seq,
                    policy=k,
                    sample_regions=len(w),
                    rms_vs_temporal=float(np.sqrt(loss / ref)),
                )
            )
    with (out / "offline_mix.csv").open("w") as f:
        wr = csv.DictWriter(f, rows[0])
        wr.writeheader()
        wr.writerows(rows)
    for k in pred:
        vals = [r["rms_vs_temporal"] for r in rows if r["policy"] == k]
        print(k, round(np.mean(vals), 4), np.round(vals, 4))


if __name__ == "__main__":
    main()
