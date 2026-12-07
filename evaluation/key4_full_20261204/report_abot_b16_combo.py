"""Report the paired ABot Key4 and engineered B16 pilot on complete KITTI sequences."""
import argparse
from pathlib import Path

import numpy as np

from report import BASE, POSE, read, write_csv
from report_pruned_pilot import routing


PILOT = Path(__file__).resolve().parents[2] / "outputs/abot_b16_key4_kitti_pilot"
LABELS = {"native": "原版 36 层", "key4": "原版＋Key4", "b16_deploy": "删 16＋工程优化",
          "b16_deploy_key4": "删 16＋工程优化＋Key4"}


def result(folder, arm, manifest):
    info = read(folder / "inference.json")
    metric = read(folder / "metrics.json")
    frames = manifest["frames"]
    end = min(512, frames)
    if any(item.get("status") != "complete" or item.get("model") != "abot" for item in (info, metric)):
        raise ValueError(f"Incomplete ABot run in {folder}")
    if info.get("frame_list_sha256") != manifest["frame_list_sha256"]:
        raise ValueError(f"Unexpected frame list in {folder}")
    if (info["source_frames"] != frames or info.get("partial") or info.get("speed_only") or
            any(item[k] != manifest[k] for item in (metric, info) for k in ("dataset", "scene", "frames"))):
        raise ValueError(f"Incomplete trajectory in {folder}")
    config = info["native"]
    deployed = arm.startswith("b16")
    key4 = arm.endswith("key4")
    retained = 20 if deployed else 36
    if (config["input_wh"] != [504, 280] or config["window"] != 12 or config["loop_closure"]
            or config["retained_blocks"] != retained):
        raise ValueError(f"ABot input, cache or backbone mismatch in {folder}")
    if (info["backend"] != ("deploy16" if deployed else "native") or info["policy"] != ("key4" if key4 else "full")
            or config["deployment"] != ("b16_c05_typed" if deployed else "original")
            or config["cuda_graph_captured"] != deployed
            or set(config["removed_blocks"]) != ({5, 6, 8, *range(9, 22)} if deployed else set())):
        raise ValueError(f"Unexpected deployment backend or pruning specification in {folder}")
    if deployed and not (0 <= config["graph_first_raw_frame"] < frames and config["graph_replays"] > 0):
        raise ValueError(f"CUDA graph was not replayed in {folder}")
    poses = np.load(folder / "poses_raw.npy")
    if poses.shape != (frames, 4, 4) or not np.isfinite(poses).all():
        raise ValueError(f"Invalid trajectory in {folder}")
    times = np.load(folder / "forward_seconds.npy")
    eff = read(folder / "efficiency.json")
    if (times.shape != (frames,)
            or not (np.isfinite(times) & (times > 0)).all()
            or (eff["warmup_frames"], eff["frames"], eff["source_sequence_frames"]) != (64, end-64, frames)):
        raise ValueError(f"Invalid measurement window in {folder}")
    window_fps = (end - 64) / times[64:end].sum(dtype=np.float64)
    if not np.isclose(window_fps, eff["fps"], rtol=1e-5):
        raise ValueError(f"FPS disagrees with per-frame times in {folder}")
    full = read(folder / "efficiency_full.json")
    full_fps = (frames-64) / times[64:].sum(dtype=np.float64)
    if (full["frames"] != frames-64 or full["warmup_frames"] != 64
            or not np.isclose(full_fps, full["fps"], rtol=1e-5)):
        raise ValueError(f"Full-run FPS disagrees with per-frame times in {folder}")
    wall = info["run_wall_seconds"]
    if not np.isfinite(wall) or wall <= 0:
        raise ValueError(f"Invalid loop time in {folder}")
    row = dict(scene=manifest["scene"], arm=arm, frames=frames, window_fps=window_fps,
               timed_frames=frames-64, timed_seconds=float(times[64:].sum(dtype=np.float64)),
               run_wall_seconds=wall, loop_wall_fps=frames/wall,
               full_fps=full_fps, graph_first_raw_frame=config["graph_first_raw_frame"],
               graph_replays=config["graph_replays"],
               window_peak_gib=eff["peak_allocated_gib"], gpu=eff["gpu"], torch=eff["torch"],
               **{k: metric["pose"][k] for k in POSE})
    if not all(np.isfinite(row[k]) and row[k] >= 0 for k in POSE):
        raise ValueError(f"Invalid pose score in {folder}")
    if key4:
        row.update(routing(folder, frames, info))
        with np.load(folder / "routing.npz") as routes:
            for branch in ("scheduled", "tracked", "fallback"):
                branch_times = times[64:][routes[branch][64:]]
                row[f"{branch}_timed_frames"] = len(branch_times)
                row[f"{branch}_timed_mean_ms"] = 1000 * branch_times.mean() if len(branch_times) else None
    else:
        with np.load(folder / "routing.npz") as routes:
            if (not np.array_equal(routes["scheduled"], np.ones(frames, dtype=bool))
                    or routes["tracked"].any() or routes["fallback"].any() or info["native_forwards"] != frames):
                raise ValueError(f"Full backbone skipped a neural forward in {folder}")
    return row


def summarize(scenes):
    rows = []
    lines = ["# ABot Key4、删 16 与工程优化", "",
             "相同 KITTI 帧清单、504×280 输入、12 帧历史窗口，点云、置信度和位姿头均执行于神经推理帧。四种配置均为本轮逐序列实测。",
             "", "| KITTI | 配置 | 同窗口 FPS ↑ | 整段推理 FPS ↑ | 循环耗时 s | 循环 FPS ↑ | 对原版推理倍速 | 对 Key4 推理倍速 | 显存 GiB | ATE m | 平移 RPE m | 旋转 RPE ° | 匹配 / 回退 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for scene in scenes:
        manifest = read(BASE / "data/kitti" / scene / "manifest.json")
        paired = {arm: result(PILOT / scene / arm, arm, manifest) for arm in LABELS}
        dense_prefix = np.load(PILOT / scene / "b16_deploy/poses_raw.npy")[:8]
        combo_prefix = np.load(PILOT / scene / "b16_deploy_key4/poses_raw.npy")[:8]
        if not np.allclose(dense_prefix, combo_prefix, rtol=1e-5, atol=1e-6):
            raise ValueError(f"B16 deployment and Key4 initialization differ on KITTI {scene}")
        if len({(r["gpu"], r["torch"]) for r in paired.values()}) != 1:
            raise ValueError("GPU models or PyTorch versions differ")
        for arm, row in paired.items():
            row["full_speedup_over_native"] = row["full_fps"] / paired["native"]["full_fps"]
            row["full_speedup_over_key4"] = row["full_fps"] / paired["key4"]["full_fps"]
            row["full_speedup_over_b16_deploy"] = row["full_fps"] / paired["b16_deploy"]["full_fps"]
            full = f"{row['full_fps']:.2f}"
            speed = f"{row['full_speedup_over_key4']:.2f}×"
            routes = f"{row['matched']} / {row['fallback']}" if "matched" in row else "—"
            lines.append(f"| {scene} | {LABELS[arm]} | {row['window_fps']:.2f} | {full} | "
                         f"{row['run_wall_seconds']:.2f} | {row['loop_wall_fps']:.2f} | "
                         f"{row['full_speedup_over_native']:.2f}× | {speed} | {row['window_peak_gib']:.2f} | "
                         f"{row['ate_m']:.4f} | {row['rpe_translation_m']:.4f} | {row['rpe_rotation_deg']:.4f} | {routes} |")
            rows.append(row)
    lines.extend(["", "同窗口 FPS 和显存覆盖第 65 帧至第 512 帧或序列结束。",
                  "整段 FPS 和所有速度倍率均覆盖第 65 帧至序列结束。同步计时包含模型计算以及 Key4 的匹配、回退及重投影，外部读图、上传与保存单独处理。",
                  "逐帧循环从首帧开始，含预热、读图、预处理、输入上传与位姿传回 CPU。模型加载和评分在循环之外。",
                  "位姿指标对完整序列作 Sim(3) 对齐。回退指普通帧改用神经推理的次数。", ""])
    if len(scenes) > 1:
        lines.extend(["| 两序列合计 | 计时段推理 FPS | 对原版倍速 | 含读图的逐帧循环 FPS |",
                      "|---|---:|---:|---:|"])
        totals = []
        for arm in LABELS:
            group = [r for r in rows if r["arm"] == arm]
            counts = {k: sum(r[k] for r in group) for k in ("frames", "timed_frames", "timed_seconds", "run_wall_seconds")}
            pooled = counts["timed_frames"] / counts["timed_seconds"]
            wall = counts["frames"] / counts["run_wall_seconds"]
            if arm == "native":
                original = pooled
            lines.append(f"| {LABELS[arm]} | {pooled:.2f} | {pooled/original:.2f}× | {wall:.2f} |")
            totals.append(dict(scene="+".join(scenes), arm=arm, **counts, full_fps=pooled,
                               loop_wall_fps=wall, full_speedup_over_native=pooled/original))
        rows.extend(totals)
        lines.extend(["", "合计用各口径的总帧数除以对应总耗时。", ""])
    lines.append("[指标与各分支耗时 CSV](comparison.csv)")
    write_csv(PILOT / "comparison.csv", rows)
    dest = PILOT / "report.md"
    tmp = dest.with_suffix(".tmp.md")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", choices=("04", "03"), default=("04", "03"))
    summarize(parser.parse_args().scenes)
