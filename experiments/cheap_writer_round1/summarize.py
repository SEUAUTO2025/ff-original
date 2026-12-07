from pathlib import Path
import csv, json, numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/write_value_round1/online"


def summarize():
    rows = []
    for seq in [
        "7scenes/chess",
        "kitti/09",
        "kitti/03",
        "7scenes/office",
        "vbr/colosseo_train0_processed_aligned",
    ]:
        root = OUT / seq
        for p in sorted(root.glob("*_0/metrics.json")):
            body = json.loads(p.read_text())
            label = body["name"]
            times = []
            nrep = 0
            for file in sorted(root.glob(label + "_[0-9]/metrics.json")):
                meta = json.loads(file.read_text())
                assert meta["gpu_exclusive"]
                with np.load(file.with_name("arrays.npz")) as z:
                    times.extend(z["seconds"][meta["timing_start"] :])
                nrep += 1
            rows.append(
                dict(
                    scene=seq,
                    policy=label,
                    n_input=body["frames"],
                    repeats=nrep,
                    fps=1 / np.mean(times),
                    writes=body["writes"],
                    cheap_writes=body["ncompact"],
                    ate_m=body["ate_local_sim3_m"],
                    ate_common_m=body["ate_common_m"],
                    rpe_t_m=body["rpe_translation_m"],
                    rpe_rot_deg=body["rpe_rotation_deg"],
                    teacher_depth_absrel_percent=body["depth_relative_pct"],
                    fallback=body["fallback"],
                )
            )
    if rows:
        with (OUT / "summary.csv").open("w") as fp:
            w = csv.DictWriter(fp, rows[0])
            w.writeheader()
            w.writerows(rows)
    return rows


if __name__ == "__main__":
    summarize()
