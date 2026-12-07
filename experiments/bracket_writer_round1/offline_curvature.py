"""Cross-scene check of a correction to two-endpoint interpolation, using only a preceding full observation."""

from pathlib import Path
import torch, numpy as np, json

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "outputs/lingbot_prune_streaming/write_v/samples"
OUT = ROOT / "outputs/write_value_round1/bracket"


def go():
    torch.set_num_threads(1)
    all = []
    for f in sorted(SRC.glob("0_*.pt")):
        z = torch.load(f, map_location="cpu", weights_only=False)
        x = z["features"].float()
        t = np.array(z["ordinals"])
        results = {}
        for typ, inds in [("special", slice(0, 5)), ("patch", slice(5, None))]:
            err = []
            corr = []
            for i in range(2, len(t) - 1):
                q = (t[i] - t[i - 1]) / (t[i + 1] - t[i - 1])
                span = (t[i + 1] - t[i - 1]) / (t[i - 1] - t[i - 2])
                v = x[:, :, inds]
                u = (1 - q) * v[i - 1] + q * v[i + 1]
                err.append(v[i] - u)
                corr.append(q * (q - 1) * ((v[i + 1] - v[i - 1]) - span * (v[i - 1] - v[i - 2])))
            err = torch.stack(err)
            corr = torch.stack(corr)
            dims = (0, 2, 3, 4)
            results[typ] = tuple(
                f.numpy()
                for f in [(err * err).mean(dims), (err * corr).mean(dims), (corr * corr).mean(dims)]
            )
        all.append((z["scene"], results))
    output = []
    for i, (scene, z) in enumerate(all):
        for typ, (E, C, B) in z.items():
            pre = [p[typ] for j, (_, p) in enumerate(all) if i != j]
            # Equalized training sequence energy; each layer gets one scalar.
            coeff = sum(c / e for e, c, b in pre) / sum(b / e for e, c, b in pre)
            coeff = coeff.clip(-0.5, 1)
            new = E - 2 * coeff * C + coeff**2 * B
            output.append(
                dict(
                    scene=scene,
                    kind=typ,
                    coeff=coeff.tolist(),
                    rmse_vs_linear=float(np.sqrt(new.sum() / E.sum())),
                )
            )
    (OUT / "offline_curvature.json").write_text(json.dumps(output, indent=2))
    print([(r["kind"], round(r["rmse_vs_linear"], 3), np.round(r["coeff"], 2)) for r in output])


if __name__ == "__main__":
    go()
