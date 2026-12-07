import json, sys, shutil, gc
from pathlib import Path
import cv2, numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
for p in ("experiments/bracket_writer_round1", "experiments/motion_writer_round1"):
    sys.path.insert(0, str(ROOT / p))
from run import run_one, get_inputs, load_model, DATA, gpu_only, dump
from bracket import BracketWriter
from interleaved import InterleavedWriter

OUT = ROOT / "outputs/write_value_round1/interleaved"
DEV = [("kitti/06", 144), ("7scenes/stairs", 144), ("vbr/ciampino_train1_processed_aligned", 224)]
TEST = [
    ("kitti/07", 256),
    ("7scenes/redkitchen", 256),
    ("vbr/spagna_train0_processed_aligned", 512),
]
BASE = ["age4", "native_matched", "skip", "project", "nospatial", "oracle_patch", "oracle_all"]
NEW = [
    "before_true_all",
    "before_true_patch",
    "before_true_state",
    "before_A",
    "before_B",
    "before_static",
    "before_proj",
    "first_true_all",
    "first_static",
    "first_proj",
    "first_visual",
]


def run(model, split, seq, n, modes):
    dest = OUT / split / seq.replace("/", "-")
    dest.mkdir(parents=True, exist_ok=True)
    if all((dest / (policy + ".verified")).exists() for policy in modes):
        return
    src = get_inputs(model, seq, n)
    for mode in modes:
        filename = dest / (mode + ".json")
        tag = dest / (mode + ".verified")
        if tag.exists():
            continue
        gc.collect()
        torch.cuda.empty_cache()
        dump(
            OUT / "progress.json",
            dict(
                split=split,
                seq=seq,
                frames=n,
                mode=mode,
                allocated_gib=torch.cuda.memory_allocated() / 2**30,
            ),
        )
        filename.unlink(missing_ok=True)
        if mode in ("age4", "native_matched", "skip", "project"):
            run_one(model, seq, src, mode, dest, 2)
            tag.touch()
            continue
        early = mode.startswith(("before", "first"))
        holders = []

        def factory(s):
            w = (InterleavedWriter if early else BracketWriter)(s, mode)
            holders.append(w)
            return w

        run_one(model, seq, src, mode, dest, 2, writer_factory=factory)
        w = holders[0]
        ev = w.events
        assert all(a < b for a, b in ev)
        dump(
            dest / (mode + "_events.json"),
            dict(
                events=ev,
                layer_counts=w.passed if early else [],
                proxy_failures=w.proxy_failures if early else 0,
            ),
        )
        if mode.startswith("oracle") or mode.startswith(("before_true", "first_true")):
            row = json.loads(filename.read_text())
            row["diagnostic_only"] = True
            row["real_neural_forwards"] += row["counts"].get("cheap", 0)
            dump(filename, row)
        if mode != "nospatial":
            with np.load(dest / "nospatial.npz") as a, np.load(dest / (mode + ".npz")) as b:
                cutoff = ev[0][1] + (0 if early else 1) if ev else len(a["poses"])
                for key in ("poses", "depth", "K", "actions"):
                    np.testing.assert_array_equal(a[key][:cutoff], b[key][:cutoff])
        if mode == "first_true_all":
            with np.load(dest / "native_matched.npz") as a, np.load(dest / (mode + ".npz")) as b:
                audit = {}
                for key in ("poses", "depth", "K", "actions"):
                    exact = (a[key] == b[key]).reshape(len(a[key]), -1).all(1)
                    audit[key] = dict(
                        exact=int(exact.sum()),
                        total=len(exact),
                        first_difference=int(np.flatnonzero(~exact)[0])
                        if not exact.all()
                        else None,
                    )
                dump(dest / "first_reader_exactness.json", audit)
        tag.touch()


def values(split, seq, mode):
    return json.loads((OUT / split / seq.replace("/", "-") / (mode + ".json")).read_text())


def ratios(split, seq, mode, base):
    x = values(split, seq, mode)
    y = values(split, seq, base)
    return np.array(
        [
            (x[k] + 1e-9) / (y[k] + 1e-9)
            for k in (
                "ate_common_m",
                "ate_local_sim3_m",
                "rpe_rotation_deg",
                "depth_delta_pct",
                "fps",
            )
        ]
    )


def choose():
    stats = {}
    for mode in ("before_static", "before_proj", "first_static", "first_proj"):
        xy = np.stack([ratios("dev", seq, mode, "nospatial") for seq, n in DEV])
        stats[mode] = dict(
            ratios=xy.tolist(),
            score=float(np.log(xy).mean(0) @ np.array([0.3, 0.19, 0.12, 0.25, -0.14])),
        )
    chosen = min(stats, key=lambda k: stats[k]["score"])
    dump(OUT / "frozen.json", dict(chosen=chosen, stats=stats))
    return chosen


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    torch.manual_seed(42)
    cv2.setRNGSeed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    w = ROOT / "weight/lingbot-map-v2-base-streaming"
    model = load_model(
        w / "model_weights.pt",
        config=w / "config.json",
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
        run(model, "dev", seq, n, BASE + NEW)
    chosen = choose()
    print("FROZEN:", chosen, flush=True)
    alternate = ("first_" if chosen.startswith("before_") else "before_") + chosen.split("_", 1)[1]
    for seq, n in TEST:
        run(
            model,
            "test",
            seq,
            n,
            BASE
            + [
                "before_true_all",
                "before_true_patch",
                "before_true_state",
                "before_A",
                "before_B",
                "first_true_all",
                alternate,
                chosen,
                "first_static",
                "first_visual",
            ],
        )
    ovs = np.array([ratios("test", seq, chosen, "nospatial") for seq, n in TEST])
    rp = np.array([ratios("test", seq, chosen, "project") for seq, n in TEST])
    rr = np.array([ratios("test", seq, chosen, "age4") for seq, n in TEST])
    geo = lambda x: np.exp(np.log(x).mean(0))
    a, b, c = geo(ovs), geo(rp), geo(rr)
    go = bool(a[0] < 0.97 and a[3] < 1.01 and b[0] < 1.02 and c[4] > 1.06)
    dump(
        OUT / "gate.json",
        dict(
            passed=go,
            vs_nospatial=a.tolist(),
            vs_project=b.tolist(),
            vs_age4=[*c[:3].tolist(), None, float(c[4])],
        ),
    )
    if go:
        # Candidate first, baselines second on reversal. Seed references are
        # never used by inference, only for geometry and causal prefix audits.
        for seq, n in TEST:
            folder = OUT / "paired" / seq.replace("/", "-")
            folder.mkdir(parents=True, exist_ok=True)
            for k in ("age4", "nospatial"):
                if not (folder / (k + ".npz")).exists():
                    shutil.copyfile(
                        OUT / "test" / seq.replace("/", "-") / (k + ".npz"), folder / (k + ".npz")
                    )
            run(model, "paired", seq, n, [chosen, "project", "nospatial", "age4"])
        for seq, n in [
            ("kitti/05", 640),
            ("7scenes/heads", 640),
            ("vbr/pincio_train0_processed_aligned", 768),
        ]:
            run(
                model,
                "long",
                seq,
                n,
                ["age4", "native_matched", "nospatial", "project", "before_A", chosen],
            )
    (OUT / "GPU_done").touch()


if __name__ == "__main__":
    main()
