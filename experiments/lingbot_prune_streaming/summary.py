"""Publish paired geometric quality at each pruning budget, including partial coverage."""
import csv
import io
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/lingbot_prune_streaming"
NAMES = {
    "base": "原共享矩阵",
    "off": "同数据重拟合静态矩阵",
    "last": "最近提交帧的特征变化",
    "lag2": "倒数第二次提交的对照",
    "edge": "写入帧与当前帧的差分监督",
    "edge_shuffle": "同场打乱差分配对",
    "memory": "提交后修正特殊 V",
    "read": "仅普通帧读到修正的特殊 V",
    "patch": "提交后修正图像 V",
    "current": "仅普通帧修改当前 V",
    "native": "完整原版",
}
METRICS = ("ate", "rpe_r", "rpe_t", "depth_abs_rel", "point_nrmse")
MAIN = {"last", "memory", "edge"}


def baseline(arm):
    if arm in ("last", "lag2", "edge", "edge_shuffle"):
        return "off"
    return "native" if arm == "base" else "base"


def geometric_mean(values):
    if not values:
        return None
    if any(v == 0 for v in values):
        return 0.0
    return math.exp(mean(math.log(v) for v in values))


def write(path, text):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text)
    temp.replace(path)


def publish(out=OUT):
    frozen = json.loads((out / "frozen_windows.json").read_text())
    scenes = {int(r["index"]):r for r in frozen["cases"]}
    paths = sorted((out / "results").glob("*/*.json"))
    source = {}
    for p in paths:
        r = json.loads(p.read_text())
        if r.get("complete"):
            key = (int(r["budget"]), r["arm"], int(r["index"]))
            if key in source:
                raise ValueError(f"Duplicate measurement {key}")
            assert r["scored_frames"] == scenes[key[2]]["scored_frames"]
            source[key] = r
    native = {r["index"]:r for r in frozen["native"]}
    overview, paired = [], []
    for budget in (12, 16):
        arms = sorted({a for b,a,i in source if b == budget}, key=lambda a:list(NAMES).index(a) if a in NAMES else 99)
        for arm in arms:
            ref = baseline(arm)
            obs = []
            for i in scenes:
                candidate = source.get((budget,arm,i))
                other = native[i] if ref == "native" else source.get((budget,ref,i))
                if candidate is None or other is None:
                    continue
                row = dict(budget=budget,arm=arm,reference=ref,index=i,dataset=candidate["dataset"],
                           scene=candidate["scene"],scored_frames=candidate["scored_frames"])
                for metric in METRICS:
                    if metric not in candidate:
                        continue
                    value, comparator = candidate[metric], other[metric]
                    if not (math.isfinite(value) and value>=0 and math.isfinite(comparator) and comparator>0):
                        raise ValueError(f"Invalid {metric} in {(budget,arm,i)}")
                    row[metric] = value
                    row[metric+"_reference"] = comparator
                    row[metric+"_ratio"] = value / comparator
                obs.append(row)
            if not obs:
                continue
            paired.extend(obs)
            data = dict(budget=budget, arm=arm, reference=ref, scenes=[r["index"] for r in obs],
                        wins=[r["index"] for r in obs if r["ate_ratio"] < 1])
            for metric in METRICS:
                data[metric] = geometric_mean([r[metric+"_ratio"] for r in obs if metric in r])
            full = len(obs)==len(scenes)
            g = {r["dataset"] for r in obs if r["index"] in data["wins"]}
            if full and arm in MAIN:
                data["pass"] = (data["ate"] <= .95 and len(data["wins"])>=4 and "kitti" in g
                                and bool(g & {"arkitscenes","tartanair"}) and data["rpe_r"]<=1.05
                                and data["depth_abs_rel"]<=1.05)
            overview.append(data)
    report = ["# LingBot 固定删 12 或 16 块的流式校正", "",
              "每帧删去相同数量的物理 block；帧数与普通帧、提交帧划分见评测清单。"
              "各行只用候选和参照都已经完成的相同片段。各列为候选除以参照的误差比，跨片段取几何平均，低于 1 表示改善。"
              "全部六段包含四段深度真值。覆盖不同时，不能直接横比表中误差比。", "",
              "| 删块数 | 校正 | 参照 | 配对片段 | ATE 比 | ATE 改善片段 | 旋转 RPE 比 | 深度 AbsRel 比 | 质量筛查 |",
              "|---:|---|---|---:|---:|---:|---:|---:|---|"]
    def fmt(v):
        return f"{v:.3f}" if v is not None else "—"
    for v in overview:
        n = len(v["scenes"])
        gate = ("通过" if v["pass"] else "未通过") if "pass" in v else ("待六段齐" if v["arm"] in MAIN else "对照")
        report.append(f"| {v['budget']} | {NAMES.get(v['arm'],v['arm'])} | {NAMES[v['reference']]} | {n}/6 | "
                      f"{fmt(v['ate'])} | {len(v['wins'])}/{n} | {fmt(v['rpe_r'])} | {fmt(v['depth_abs_rel'])} | {gate} |")
    if not overview:
        report.append("\n尚无完成配对的流式轨迹。")
    report += ["", "逐场结果与总体判据可用于复查，[逐场配对](paired.csv)、[逐帧角色分组指标](metrics.csv)、[实验设计](protocol.md)。"]
    values = io.StringIO()
    fields = ["budget","arm","reference","index","dataset","scene","scored_frames"] + [
        field for m in METRICS for field in (m,m+"_reference",m+"_ratio")]
    writer = csv.DictWriter(values,fields)
    writer.writeheader()
    writer.writerows(paired)
    write(out / "paired.csv",values.getvalue())
    write(out / "summary.json",json.dumps(dict(quality_runs=len(source),comparisons=overview),indent=2,allow_nan=False)+"\n")
    write(out / "report.md","\n".join(report)+"\n")


if __name__=="__main__":
    publish()
