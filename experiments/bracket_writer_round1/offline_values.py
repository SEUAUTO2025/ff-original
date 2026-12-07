"""Temporal reconstruction of archived unpruned V entries at fixed pixel indices."""

from pathlib import Path
import csv, torch, numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "outputs/lingbot_prune_streaming/write_v/samples"
OUT = ROOT / "outputs/write_value_round1/bracket"


def run():
    torch.set_num_threads(1)
    rows = []
    for f in sorted(SRC.glob("0_*.pt")):
        z = torch.load(f, weights_only=False, map_location="cpu")
        v = z["features"].float()
        tm = z["ordinals"]
        for section, sl in [("special", slice(0, 5)), ("patch", slice(5, None))]:
            arr = v[:, :, sl]
            totals = {
                k: 0.0
                for k in ("past", "future", "linear", "mean", "past_extrap", "mismatched_right")
            }
            for i in range(2, len(tm) - 1):
                w = (tm[i] - tm[i - 1]) / (tm[i + 1] - tm[i - 1])
                span = (tm[i] - tm[i - 1]) / (tm[i - 1] - tm[i - 2])
                a, b = arr[i - 1], arr[i + 1]
                c = arr[i]
                cand = dict(
                    past=a,
                    future=b,
                    linear=(1 - w) * a + w * b,
                    mean=(a + b) / 2,
                    past_extrap=a + span * (a - arr[i - 2]),
                    mismatched_right=(1 - w) * a + w * arr[(i + 8) % len(tm)],
                )
                for name, pr in cand.items():
                    totals[name] += (pr - c).square().mean().item()
            rows.append(
                dict(
                    scene=z["scene"],
                    section=section,
                    target_writes=len(tm) - 3,
                    **{k: np.sqrt(v / totals["past"]) for k, v in totals.items()},
                )
            )
    with (OUT / "offline_values.csv").open("w") as fp:
        w = csv.DictWriter(fp, rows[0])
        w.writeheader()
        w.writerows(rows)
    for part in ["special", "patch"]:
        arr = [r for r in rows if r["section"] == part]
        print(
            part,
            {
                k: round(np.mean([r[k] for r in arr]), 4)
                for k in ("future", "linear", "mean", "past_extrap", "mismatched_right")
            },
        )


if __name__ == "__main__":
    run()
