"""Serial paired Age4 and compact-write rollouts with genuine recurrent state."""

import json, os, sys, time
from pathlib import Path
import cv2
import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/surface_budget"))
sys.path.insert(0, str(ROOT / "experiments/key4_refresh_value"))
from ling_exp import Regional, load_model
from metrics import summarize_pose, teacher_scale
from time_policy import gpu_processes
from lingbot_map2.aggregator.stream import Stream
from lingbot_map2.utils.load_fn import uniform_keyframe_ids
from compact import Writer, Config

OUT = ROOT / "outputs/write_value_round1/online"
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "evaluation/lingbot2_vs_abot_20261130/data"
DPT_GRID = (slice(4, None, 8), slice(4, None, 8))
CONFIGS = {
    "verify_full": Config(5, 16, 4, 1, "plain"),
    "local": Config(5, 16, 4, 3, "plain"),
    "aligned": Config(5, 16, 4, 3, "align"),
    "identity": Config(5, 16, 4, 3, "identity"),
    "short": Config(5, 10, 4, 3, "align"),
    "wide": Config(1, 16, 4, 4, "align"),
    "localshort": Config(5, 10, 4, 3, "plain"),
}


def store(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def exclusive():
    processes = gpu_processes()
    return processes is not None and all(int(row.split(",")[0]) == os.getpid() for row in processes)


def inputs(model, scene, n):
    m = json.loads((DATA / scene / "manifest.json").read_text())
    paths = m["images"][:n]
    xs = [model.prepare(f).to(model.device) for f in paths]
    ids = set(uniform_keyframe_ids(m["frames"], prefix=8))
    return xs, np.load(m["gt"])[: len(paths)], ids, m


@torch.inference_mode()
def execute(model, inps, scene, name, repeat, save=True):
    frames, gt, ids, m = inps
    dest = OUT / scene / f"{name}_{repeat}"
    done = dest / "metrics.json"
    if done.exists() and save:
        return json.loads(done.read_text())
    C = CONFIGS.get(name)
    ss = Regional(model, "matching")
    model._stream = ss
    writer = Writer(ss, C) if C is not None else None
    poses = []
    depth = []
    intr = []
    cost = []
    routes = []
    shared = True
    cv2.setRNGSeed(42)
    torch.manual_seed(42)
    try:
        for i, image in enumerate(frames):
            if i % 64 == 0:
                shared = shared and exclusive()
            commit = i in ids
            ss.rid = i
            heavy = commit or i - ss.anchor_id >= 4
            torch.cuda.synchronize()
            start = time.perf_counter()
            if heavy:
                c = writer.ncheap if writer else 0
                if writer and commit and ss.ready:
                    pred = writer.run(image)
                else:
                    pred = Stream.online(ss, image, persistent=commit)
                if pred is not None:
                    ss.anchor_update(model.prepare(image), pred)
                kind = (
                    ("compact" if writer and writer.ncheap > c else "write") if commit else "native"
                )
            else:
                pred = ss.online(image, persistent=False)
                kind = "match" if ss.tracked else "fallback"
            torch.cuda.synchronize()
            cost.append(time.perf_counter() - start)
            routes.append(kind)
            if pred is not None:
                p = pred["poses_c2w"].float().reshape(-1, 4, 4).cpu().numpy().copy()
                assert len(poses) == i + 1 - len(p)
                poses.extend(p)
                z = (
                    pred["depth"]
                    .float()
                    .reshape(-1, 288, 512)[:, DPT_GRID[0], DPT_GRID[1]]
                    .cpu()
                    .numpy()
                )
                depth.extend(z.copy())
                intr.extend(pred["intrinsics"].float().reshape(-1, 3, 3).cpu().numpy().copy())
        assert ss._count == sum(i < len(frames) for i in ids)
    finally:
        ss.close()
    shared = shared and exclusive()
    P = np.asarray(poses)
    D = np.asarray(depth)
    K = np.asarray(intr)
    assert len(P) == len(frames) and np.isfinite(P).all() and np.isfinite(D).all() and np.all(D > 0)
    if not save:
        return
    dest.mkdir(parents=True, exist_ok=True)
    if name == "age4":
        p0 = P
        d0 = D
    else:
        with np.load(dest.parent / "age4_0" / "arrays.npz") as f:
            p0 = f["poses"]
            d0 = f["depth"]
    start = min(32, len(frames) // 3)
    tt = np.asarray(cost)
    rt = np.asarray(routes)
    ix = np.arange(len(tt)) >= start
    metrics = summarize_pose(P, gt, teacher_scale(p0, gt), native_poses=p0)
    metrics.update(
        name=name,
        scene=scene,
        frames=len(P),
        timing_start=start,
        fps=1.0 / tt[ix].mean(),
        elapsed_ms=tt[ix].mean() * 1000,
        ncompact=routes.count("compact"),
        writes=sum(i < len(frames) for i in ids),
        fallback=routes.count("fallback"),
        depth_relative_pct=float(100 * np.mean(np.abs(D - d0) / d0)),
        gpu_exclusive=bool(shared),
        route_ms={
            k: float(tt[(rt == k) & ix].mean() * 1000)
            for k in set(routes)
            if ((rt == k) & ix).any()
        },
    )
    print(
        "RESULT",
        scene,
        name,
        repeat,
        round(metrics["fps"], 2),
        round(metrics["ate_local_sim3_m"], 5),
        round(metrics["ate_common_m"], 5),
        round(metrics["depth_relative_pct"], 3),
        metrics["route_ms"],
        flush=True,
    )
    np.savez_compressed(dest / "arrays.npz", poses=P, depth=D, intrinsics=K, route=rt, seconds=tt)
    store(done, metrics)
    assert shared, "shared GPU: discard timings"
    return metrics


def recoverable(call, *args):
    global Writer
    import compact, importlib, traceback

    for attempt in range(3):
        marker = Path(compact.__file__).stat().st_mtime_ns
        try:
            return call(*args)
        except Exception:
            traceback.print_exc()
            print("WAIT_FOR_PATCH", flush=True)
            for _ in range(45):
                if Path(compact.__file__).stat().st_mtime_ns != marker:
                    break
                time.sleep(2)
            else:
                raise
            if args and getattr(args[0], "_stream", None) is not None:
                args[0]._stream.close()
            Writer = importlib.reload(compact).Writer
    raise RuntimeError("repeated failure")


def main():
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    weights = ROOT / "weight/lingbot-map-v2-base-streaming"
    print("LOAD", flush=True)
    model = load_model(
        weights / "model_weights.pt",
        config=weights / "config.json",
        compile=True,
        depth=True,
        max_frames=1024,
        device="cuda",
    )
    path = json.loads((DATA / "7scenes/chess/manifest.json").read_text())["images"]
    model.warmup(path[:10], output_device="cuda")
    print("WARM_COMPACT", flush=True)
    smoke = inputs(model, "7scenes/chess", 24)
    execute(model, smoke, "smoke/chess", "age4", 0)
    mirror = execute(model, smoke, "smoke/chess", "verify_full", 0)
    assert mirror["depth_relative_pct"] < 1e-6, mirror
    with (
        np.load(OUT / "smoke/chess/age4_0/arrays.npz") as a,
        np.load(OUT / "smoke/chess/verify_full_0/arrays.npz") as b,
    ):
        np.testing.assert_array_equal(a["poses"], b["poses"])
    recoverable(execute, model, smoke, "7scenes/chess", "wide", -1, False)
    del smoke
    print("WARM_DONE", flush=True)
    dev = ["7scenes/chess", "kitti/09"]
    screening = ["age4", "local", "aligned", "identity", "short", "localshort", "wide"]
    B = {}
    d = {}
    for sc in dev:
        inp = inputs(model, sc, 144)
        B[sc] = {}
        for mode in screening:
            B[sc][mode] = recoverable(execute, model, inp, sc, mode, 0)
        del inp
    # Freeze with equal weighting per discovery scene; use common gauge as guard
    # and model depth only to select. Holdout scorer also reports GT local ATE.
    for name in screening[1:]:
        rr = []
        for sc in dev:
            a = B[sc][name]
            b = B[sc]["age4"]
            rr.append(
                [
                    a["fps"] / b["fps"],
                    a["ate_local_sim3_m"] / b["ate_local_sim3_m"],
                    a["ate_common_m"] / b["ate_common_m"],
                    a["rpe_rotation_deg"] / b["rpe_rotation_deg"],
                    a["depth_relative_pct"],
                ]
            )
        s = np.array(rr)
        value = np.mean(np.log(s[:, 0])) - np.mean(
            np.maximum(0, s[:, 1] - 1.03)
            + 0.35 * np.maximum(0, s[:, 2] - 1.08)
            + 0.25 * np.maximum(0, s[:, 3] - 1.12)
            + 0.2 * np.maximum(0, s[:, 4] - 1.0)
        )
        d[name] = dict(rows=rr, value=float(value))
    best = max(d, key=lambda k: d[k]["value"])
    out = {
        "best": best,
        "diagnostics": d,
        "discovery": dev,
        "rows": [
            "fps_ratio",
            "ate_local_ratio",
            "ate_common_ratio",
            "rot_rpe_ratio",
            "depth_vs_age4_pct",
        ],
    }
    store(OUT / "selection.json", out)
    print("SELECT", best, flush=True)
    comparisons = [best]
    if CONFIGS[best].mode != "plain":
        matched = "matchedlocal"
        cfg = CONFIGS[best]
        CONFIGS[matched] = Config(cfg.first, cfg.last, cfg.ratio, cfg.interval, "plain")
        comparisons.append(matched)
    elif best == "localshort":
        comparisons.append("short")
    else:
        comparisons.append("aligned")
    for i, sc in enumerate(["kitti/03", "7scenes/office", "vbr/colosseo_train0_processed_aligned"]):
        inp = inputs(model, sc, 192)
        for rep, order in enumerate(
            [["age4"] + comparisons, list(reversed(comparisons)) + ["age4"]]
        ):
            for name in order:
                recoverable(execute, model, inp, sc, name, rep)
        del inp
    (OUT / "GPU_done").touch()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
