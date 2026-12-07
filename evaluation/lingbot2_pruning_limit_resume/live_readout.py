"""Publish the current full-sequence pass boundary and paired partial results."""
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parents[2] / "outputs/lingbot2_pruning_limit_resume"


def read(path):
    return json.loads(path.read_text())


def block_ranges(cuts):
    return "、".join(f"{2*a+1}–{2*b+2}" for a, b in cuts)


def render():
    status = read(OUT / "status.json")
    completed = read(OUT / "completed.json")
    with (OUT / "per_sequence.csv").open() as f:
        rows = list(csv.DictReader(f))
    base = {r["scene"]: r for r in rows if r["candidate"] == "original"}
    assert len(base) == 11
    native = mean(float(r["ate_m"]) for r in base.values())
    entries = read(OUT / "queue.json")["candidates"]
    phases = {"complete": "完成", "kitti": "整条序列推理", "preparing_maps": "准备校正矩阵", "error": "中断"}
    lines = ["# LingBot v2 删层极限 · 完整 KITTI", "",
             f"更新于 {datetime.now().astimezone():%Y-%m-%d %H:%M:%S %Z}。状态为{phases.get(status['phase'],status['phase'])}。",
             "", f"原版在 11 条完整序列上的平均 ATE 为 **{native:.3f} m**。按此前约定，ATE 在原版的 110% 以内"
             f"（≤ **{1.10*native:.3f} m**）算通过。每条序列独立做一次 Sim(3) 对齐，再对 11 条等权平均。"
             "普通帧和关键帧都删，每段出口用校准数据拟合的线性映射恢复特征。输入 512×288，滑窗 64，完整 K/V，原位姿和深度头。", "",
             "## 已跑齐的布局", "",
             "| 删除块数 | 跳过的物理块（从 1 起） | 校正 | ATE (m) ↓ | 较原版 | 平移 RPE (m) ↓ | 旋转 RPE (°) ↓ | KITTI 10 独卡 FPS ↑ |",
             "|---:|---|---|---:|---:|---:|---:|---:|",
             f"| 0 | 原版 | — | {native:.3f} | — | {mean(float(r['rpe_translation_m']) for r in base.values()):.3f} | "
             f"{mean(float(r['rpe_rotation_deg']) for r in base.values()):.3f} | {float(base['10']['fps']):.2f} |"]
    for v in sorted(completed.values(), key=lambda t:(t["candidate"]["blocks"],t["macro"]["ate_m"])):
        spec, out = v["candidate"], v["macro"]
        cal = ("分类型" if spec["kind"] == "typed" else "共享") + ("，逐段重拟合" if spec["method"] == "sequential" else "")
        lines.append(f"| {spec['blocks']} | {block_ranges(spec['cuts'])} | {cal} | {out['ate_m']:.3f}"
                     f" | {v['ratios']['ate_m']-1:+.1%} | {out['rpe_translation_m']:.3f} | "
                     f"{out['rpe_rotation_deg']:.3f} | {out['fps_kitti10_isolated']:.2f} |")
    lines.extend(["", "## 已完成搜索的精度边界", "",
                  "| 允许的 ATE 增幅 | 当前已验证能删的最多块数 |", "|---:|---|"])
    for tol in (.05,.10,.20):
        allowed = [v["candidate"]["blocks"] for v in completed.values() if v["macro"]["ate_m"]<=native*(1+tol)]
        lines.append(f"| {tol:.0%} | {max(allowed) if allowed else '暂无通过的删层布局'} |")
    lines.extend(["", "该边界仅覆盖表中实际测过的布局。KITTI 用于比较候选和判断 ATE。", ""])
    current = next((e for e in entries if e["id"] == status.get("candidate")), None)
    if current is not None and current["id"] not in completed:
        done = {r["scene"]: r for r in rows if r["candidate"] == current["id"]}
        lines.extend(["## 当前布局", "",
                      f"删 {current['blocks']} 块，物理块为 {block_ranges(current['cuts'])}。已有 {len(done)}/11 条计分。"])
        for sc in status.get("active_scenes", []):
            path=OUT/"results"/current["id"]/sc/"progress.json"
            if path.is_file():
                progress=read(path)
                lines.append(f"- KITTI {sc} 已推理 {progress['frame']:,}/{int(base[sc]['frames']):,} 帧。")
        if done:
            val=mean(float(r["ate_m"]) for r in done.values())
            ref=mean(float(base[k]["ate_m"]) for k in done)
            lines.extend(["", f"仅对已完成的相同序列（{', '.join(sorted(done))}），"
                          f"ATE 为原版 {ref:.3f} m、删层 {val:.3f} m。完整指标待 11 条跑齐。"])
    lines.extend(["", "[逐序列指标](per_sequence.csv) · [候选与触发条件](queue.json) · [已完成的配置](completed.json)"])
    dst=OUT/"progress.md"
    tmp=dst.with_suffix(".tmp.md")
    tmp.write_text("\n".join(lines)+"\n")
    tmp.replace(dst)
    return status["phase"]


if __name__ == "__main__":
    watch="--watch" in sys.argv
    while True:
        phase=render()
        if not watch or phase in {"complete", "error"}:
            break
        time.sleep(30)
