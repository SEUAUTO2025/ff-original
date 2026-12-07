"""Compare full-sequence KITTI Key4 runs against the paired pruned-backbone pilot."""
import argparse
import json
from pathlib import Path

import numpy as np

from report import BASE, POSE, write_csv


ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "outputs/key4_pruned12_kitti_pilot"
PRUNING = ROOT / "outputs/lingbot2_pruning_limit_resume"
SPEC_ID = "b12_01-01_05-05_07-10_typed_rollout_dense_v1"
LABELS = {"native": "原版", "pruned12": "删 12", "key4": "Key4", "key4_pruned12": "Key4＋删 12"}


def read(path):
    return json.loads(path.read_text())


def routing(folder, frames, info):
    with np.load(folder / "routing.npz") as data:
        scheduled, matched, fallback = (data[k] for k in ("scheduled", "tracked", "fallback"))
        anchors = data["anchor_ids"]
    expected = np.arange(frames) < 8
    expected[11::4] = True
    if any(mask.shape != (frames,) or mask.dtype != np.bool_ for mask in (scheduled, matched, fallback)):
        raise ValueError(f"Incomplete Key4 routes in {folder}")
    if not np.array_equal(scheduled, expected) or not np.all(scheduled.astype(int) + matched + fallback == 1):
        raise ValueError(f"Key4 schedule or branch coverage differs in {folder}")
    # The reference used on each ordinary frame is the last neural output, including fallbacks.
    neural = scheduled | fallback
    previous = np.maximum.accumulate(np.where(neural, np.arange(frames), -1))
    if anchors.shape != (frames,) or not np.array_equal(anchors[8:], previous[7:-1]):
        raise ValueError(f"Tracking anchor differs from the most recent neural frame in {folder}")
    counts = dict(scheduled=int(scheduled.sum()), matched=int(matched.sum()),
                  fallback=int(fallback.sum()), native_forwards=int(neural.sum()))
    if any(info[k] != n for k, n in counts.items()):
        raise ValueError(f"Inference metadata disagrees with recorded routing in {folder}")
    return counts


def scene_rows(scene):
    manifest = read(BASE / "data/kitti" / scene / "manifest.json")
    frames = manifest["frames"]
    spec = read(PRUNING / "specs" / (SPEC_ID + ".json"))
    locations = {
        "native": BASE / "results/kitti" / scene / "lingbot2",
        "pruned12": PRUNING / "results" / SPEC_ID / scene,
        "key4": PILOT / scene / "key4",
        "key4_pruned12": PILOT / scene / "key4_pruned12",
    }
    rows = []
    for arm, folder in locations.items():
        info, metrics = read(folder / "inference.json"), read(folder / "metrics.json")
        if any(d[k] != manifest[k] for d in (info, metrics) for k in ("dataset", "scene", "frames")):
            raise ValueError(f"Sequence mismatch in {folder}")
        if (info["status"] != "complete" or metrics["status"] != "complete" or info["speed_only"]
                or info.get("partial") or info["frame_list_sha256"] != manifest["frame_list_sha256"]):
            raise ValueError(f"Invalid sequence coverage in {folder}")
        expected_spec = spec if arm in ("pruned12", "key4_pruned12") else None
        if info["native"].get("pruning_spec") != expected_spec or info["native"]["input_wh"] != [512, 288]:
            raise ValueError(f"Unexpected pruning spec or input size in {folder}")
        row = dict(scene=scene, arm=arm, frames=frames, **{k: metrics["pose"][k] for k in POSE})
        if arm != "pruned12":
            times = np.load(folder / "forward_seconds.npy")
            eff = read(folder / "efficiency.json")
            if times.shape != (frames,) or not np.all(np.isfinite(times) & (times > 0)):
                raise ValueError(f"Invalid per-frame time in {folder}")
            if (eff["warmup_frames"], eff["frames"]) != (64, min(512, frames)-64):
                raise ValueError(f"Unexpected memory measurement window in {folder}")
            row["fps_after64"] = (frames-64) / times[64:].sum(dtype=np.float64)
            row["peak_allocated_gib_window"] = eff["peak_allocated_gib"]
        if arm.startswith("key4"):
            row.update(routing(folder, frames, info))
        rows.append(row)
    rows[-1]["speedup_over_key4"] = rows[-1]["fps_after64"] / rows[-2]["fps_after64"]
    return rows


def summarize(scenes):
    rows = [r for scene in scenes for r in scene_rows(scene)]
    lines = ["# LingBot v2 · Key4 与删 12 组合验证", "",
             "KITTI 各序列逐帧评测。原版、单独删层使用归档结果，Key4 与组合方案使用本轮配对结果。",
             "删层位置为物理 block 3–4、11–12、15–22，使用相同的密集校准矩阵。", "",
             "| KITTI | 方案 | ATE (m) ↓ | 相邻平移 RPE (m) ↓ | 相邻旋转 RPE (°) ↓ | FPS ↑ | 显存 (GiB) ↓ | 匹配帧 | 回退帧 | 相对 Key4 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        fps = f"{r['fps_after64']:.2f}" if "fps_after64" in r else "—"
        memory = f"{r['peak_allocated_gib_window']:.2f}" if "peak_allocated_gib_window" in r else "—"
        speedup = f"{r['speedup_over_key4']:.3f}×" if "speedup_over_key4" in r else "—"
        lines.append(f"| {r['scene']} | {LABELS[r['arm']]} | {r['ate_m']:.4f} | {r['rpe_translation_m']:.4f} | "
                     f"{r['rpe_rotation_deg']:.4f} | {fps} | {memory} | {r.get('matched','—')} | "
                     f"{r.get('fallback','—')} | {speedup} |")
    lines.extend(["", "位姿用整条轨迹做一次 Sim(3) 对齐。速度为舍弃前 64 帧后的总帧数除以同步推理耗时，"
                  "Key4 计入匹配和回退，图像读取、输入上传与导出在计时之外。"
                  "显存为各组共同窗口内的分配峰值，从第 65 帧到第 512 帧或序列末尾。"
                  "单独删 12 的归档实验与其他质量任务并行，此处仅列其精度。",
                  "", "[完整精度与分支计数](comparison.csv)"])
    write_csv(PILOT / "comparison.csv", rows)
    temp = PILOT / "report.tmp.md"
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(PILOT / "report.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", choices=("04", "03"), default=("04", "03"))
    summarize(parser.parse_args().scenes)
