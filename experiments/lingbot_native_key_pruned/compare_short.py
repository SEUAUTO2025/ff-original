"""Build the matched five-clip comparison after all short-sequence methods finish."""
import argparse
import csv
from pathlib import Path

import numpy as np

from policy import select_keys
from runner import RESULTS, read, save

CLIPS = ("04/0_271", "01/430_240", "07/430_240", "02/2210_240", "08/1915_240")
GROUPS = {"all": CLIPS, "exploration": CLIPS[:3], "held_out": CLIPS[3:]}
METHODS = ("legacy", "cap50", "cap75", "b12", "b14", "b16", "b18")
FIELDS = ("ate_m", "rpe_translation_m", "rpe_rotation_deg")


def clip_rows(base, clip):
    study = base / "policy_study" / clip
    legacy_info = read(study / "legacy/inference.json")
    rows = {}
    for method in METHODS:
        static = method.startswith("b")
        folder = base / "short_static" / method / clip if static else study / method
        info = read(folder / "inference.json")
        stats = read(folder / "metrics.json")
        if any(info.get(key) != legacy_info.get(key) for key in (
                "frames", "input_sha256", "checkpoint_sha256", "start", "scene", "status")) or info["status"] != "complete":
            raise ValueError(f"Incompatible clip identity in {folder}")
        count = info["frames"]
        expected = list(range(count)) if static else select_keys(count, method)
        if info["persistent_raw_ids"] != expected:
            raise ValueError(f"Unexpected persistent schedule at {folder}")
        if static and (info["routing"]["prefix_removed_blocks"] != int(method[1:])
                       or info["routing"]["key_removed_blocks"] != int(method[1:])):
            raise ValueError(f"Unexpected static layer routing in {folder}")
        ref = rows.get("legacy", {}).get("metrics")
        if static and any(abs(stats["native"][k] - ref[k]) > 1e-9 for k in FIELDS):
            raise ValueError(f"Static reference differs from full native baseline at {folder}")
        metrics = stats["pruned"] if static else stats
        rows[method] = dict(frames=count, keys=len(expected), metrics={k: metrics[k] for k in FIELDS})
    return rows


def summarize(data, clips, method):
    out = dict(clips=len(clips), frames=sum(data[c][method]["frames"] for c in clips),
               keys=sum(data[c][method]["keys"] for c in clips))
    for k in FIELDS:
        values = np.array([data[c][method]["metrics"][k] for c in clips])
        refs = np.array([data[c]["legacy"]["metrics"][k] for c in clips])
        ratios = values / refs
        worst = int(np.argmax(ratios))
        out[k] = float(values.mean())
        out[k + "_ratio"] = float(values.mean() / refs.mean())
        out[k + "_worst_ratio"] = float(ratios[worst])
        out[k + "_worst_clip"] = clips[worst]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=RESULTS.parent)
    args = parser.parse_args()
    data = {c: clip_rows(args.base, c) for c in CLIPS}
    groups = {g: {m: summarize(data, clips, m) for m in METHODS} for g, clips in GROUPS.items()}
    out = args.base / "short_static"
    save(out / "comparison.json", dict(clips=data, groups=groups, subsets=GROUPS,
                                        macro="equal-weight clip means; ratios divide by the matched full-write original"))
    with (out / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("group", "method", *groups["all"]["legacy"].keys()))
        writer.writeheader()
        for g, metrics in groups.items():
            for method, row in metrics.items():
                writer.writerow(dict(group=g, method=method, **row))
        for c in CLIPS:
            for method in METHODS:
                writer.writerow(dict(group=c, method=method, **summarize(data, (c,), method)))
    text = ["# KITTI 短片策略对照", "",
            "各段使用相同输入和初始化，逐段对齐一次 Sim(3) 并评估全部输出帧。下表各列为相对原版全帧写入的误差倍数。分组结果按片段等权求均值后计算比值，完整逐段误差见 comparison.csv。"]
    for group, title in (("all", "五段汇总"), ("exploration", "前三段"), ("held_out", "后两段")):
        text.extend(["", "## " + title, "", "| 方法 | ATE | 平移 RPE | 旋转 RPE | 最差单段 ATE / 平移 RPE / 旋转 RPE |",
                     "|---|---:|---:|---:|---:|"])
        for m, stats in groups[group].items():
            display = "原版全写入" if m == "legacy" else (
                "原版 " + m if m.startswith("cap") else "全帧删 " + m[1:] + " 层")
            avg = " | ".join(f"{stats[k+'_ratio']:.3f}" for k in FIELDS)
            worst = " / ".join(f"{stats[k+'_worst_ratio']:.3f}" for k in FIELDS)
            text.append(f"| {display} | {avg} | {worst} |")
    (out / "comparison.md").write_text("\n".join(text) + "\n")
    for method, stats in groups["all"].items():
        print(method, *(round(stats[k+"_ratio"], 4) for k in FIELDS))


if __name__ == "__main__":
    main()
