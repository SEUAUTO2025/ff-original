"""Causal replay with delayed recovery of unmaterialized spatial history."""

import json, sys, shutil
from pathlib import Path
import cv2, numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "experiments/motion_writer_round1"
sys.path.insert(0, str(P))
from run import run_one, get_inputs, load_model, DATA, gpu_only, dump
from bracket import BracketWriter

OUT = ROOT / "outputs/write_value_round1/bracket"
DEV = [("kitti/06", 144), ("7scenes/stairs", 144), ("vbr/ciampino_train1_processed_aligned", 224)]
TEST = [("kitti/10", 240), ("7scenes/pumpkin", 240), ("vbr/campus_train1_processed_aligned", 384)]
CANDIDATES = ["mean", "bracket", "bracket_state", "stateonly"]


def run(model, split, seq, n, period, modes):
    dest = OUT / split / seq.replace("/", "-")
    dest.mkdir(parents=True, exist_ok=True)
    inp = get_inputs(model, seq, n)
    for mode in modes:
        dump(
            OUT / "progress.json",
            dict(phase=split, seq=seq, policy=mode, raw_frames=n, period=period),
        )
        native_mode = mode in ("age4", "project", "native_matched", "special", "skip")
        completed = dest / (mode + ".json") if native_mode else dest / (mode + ".verified")
        if completed.exists():
            continue
        if native_mode:
            run_one(model, seq, inp, mode, dest, period)
        else:
            # run_one caches completed raw files before our causal audit. Rebuild
            # an interrupted/unverified result before starting the cache test.
            (dest / (mode + ".json")).unlink(missing_ok=True)
            holders = []

            def factory(s):
                holders.append(BracketWriter(s, mode))
                return holders[-1]

            try:
                run_one(model, seq, inp, mode, dest, period, writer_factory=factory)
            except Exception:
                if model._stream is not None:
                    model._stream.close()
                raise
            if mode.startswith("oracle"):
                fname = dest / (mode + ".json")
                row = json.loads(fname.read_text())
                row["real_neural_forwards"] += row["counts"].get("cheap", 0)
                row["diagnostic_only"] = True
                row["description"] = (
                    "Online expensive native target captured on a reversible shadow write; hidden until later full endpoint. Not a speed candidate."
                )
                dump(fname, row)
            events = holders[-1].events
            assert all(c < b for c, b in events)
            dump(dest / (mode + "_events.json"), dict(events=events))
            if mode != "nospatial":
                with np.load(dest / "nospatial.npz") as a, np.load(dest / (mode + ".npz")) as b:
                    first_repair = events[0][1] if events else len(a["poses"]) - 1
                    for key in ("poses", "depth", "K", "actions"):
                        np.testing.assert_array_equal(
                            a[key][: first_repair + 1], b[key][: first_repair + 1]
                        )
            completed.touch()
    del inp


def select():
    stats = {}
    for mode in CANDIDATES:
        q = []
        for seq, _ in DEV:
            p = OUT / "dev" / seq.replace("/", "-")

            def get(x):
                return json.loads((p / (x + ".json")).read_text())

            x = get(mode)
            base = get("nospatial")
            incoming = get("project")
            q.append(
                [
                    x["ate_local_sim3_m"] / base["ate_local_sim3_m"],
                    x["ate_common_m"] / base["ate_common_m"],
                    (x["depth_delta_pct"] + 1e-9) / (base["depth_delta_pct"] + 1e-9),
                    x["rpe_rotation_deg"] / base["rpe_rotation_deg"],
                    x["fps"] / base["fps"],
                    x["ate_common_m"] / incoming["ate_common_m"],
                ]
            )
        q = np.array(q)
        value = np.log(q).mean(0) @ np.array([0.19, 0.25, 0.24, 0.18, -0.14, 0])
        stats[mode] = dict(rows=q.tolist(), value=float(value))
    chosen = min(stats, key=lambda k: stats[k]["value"])
    dump(
        OUT / "frozen.json",
        dict(
            chosen=chosen,
            stats=stats,
            order=["ATE", "commonATE", "depthDelta", "rotationRPE", "FPS", "commonATE_vs_project"],
        ),
    )
    return chosen


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    torch.manual_seed(42)
    cv2.setRNGSeed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    weights = ROOT / "weight/lingbot-map-v2-base-streaming"
    model = load_model(
        weights / "model_weights.pt",
        config=weights / "config.json",
        compile=True,
        depth=True,
        max_frames=1024,
        device="cuda",
    )
    warm = json.loads((DATA / "kitti/07/manifest.json").read_text())["images"][:10]
    print("WARM", flush=True)
    model.warmup(warm, output_device="cuda")
    gpu_only()
    for seq, n in DEV:
        run(
            model,
            "dev",
            seq,
            n,
            2,
            [
                "age4",
                "native_matched",
                "skip",
                "project",
                "nospatial",
                "delayedA",
                "delayedB",
                "static",
                "oracle_patch",
                "oracle_all",
            ]
            + CANDIDATES,
        )
    chosen = select()
    print("SELECTED", chosen, flush=True)
    for seq, n in TEST:
        run(
            model,
            "test",
            seq,
            n,
            2,
            [
                "age4",
                "native_matched",
                "project",
                "nospatial",
                "delayedA",
                "delayedB",
                "oracle_patch",
                "oracle_all",
                chosen,
            ]
            if chosen != "stateonly"
            else [
                "age4",
                "native_matched",
                "project",
                "nospatial",
                "delayedA",
                "delayedB",
                "oracle_patch",
                "oracle_all",
                "bracket",
                "stateonly",
            ],
        )
    # Time the held-out candidate before its two native/cheap baselines too.
    # Seed NPZs supply only offline metric/parity references; run_one never
    # reads these files during inference. Copy, because local repeats overwrite.
    for seq, n in TEST:
        name = seq.replace("/", "-")
        folder = OUT / "paired" / name
        folder.mkdir(parents=True, exist_ok=True)
        for k in ("age4", "nospatial"):
            if not (folder / (k + ".npz")).exists():
                shutil.copyfile(OUT / "test" / name / (k + ".npz"), folder / (k + ".npz"))
        run(model, "paired", seq, n, 2, [chosen, "nospatial", "age4"])
    ratios = []
    for seq, _ in TEST:
        folder = OUT / "test" / seq.replace("/", "-")

        def read(k):
            return json.loads((folder / (k + ".json")).read_text())

        c = read(chosen)
        a = read("nospatial")
        b = read("project")
        n = read("age4")
        ratios.append(
            [
                c["ate_common_m"] / a["ate_common_m"],
                (c["depth_delta_pct"] + 1e-9) / (a["depth_delta_pct"] + 1e-9),
                c["ate_common_m"] / b["ate_common_m"],
                c["fps"] / n["fps"],
            ]
        )
    z = np.exp(np.log(np.maximum(np.asarray(ratios), 1e-9)).mean(0))
    go = bool(z[0] < 0.98 and z[1] < 1.02 and z[2] < 1.03 and z[3] > 1.04)
    dump(OUT / "long_gate.json", dict(geomean=z.tolist(), passed=go, per_scene=ratios))
    if go:
        for seq, n in [
            ("kitti/05", 640),
            ("7scenes/heads", 640),
            ("vbr/campus_train0_processed_aligned", 768),
        ]:
            run(
                model,
                "prospective",
                seq,
                n,
                2,
                ["age4", "project", "nospatial", "delayedA", "delayedB", chosen],
            )
    (OUT / "GPU_done").touch()


if __name__ == "__main__":
    main()
