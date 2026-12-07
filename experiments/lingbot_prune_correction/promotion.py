"""Summarize paired stream metrics under the frozen shared-map promotion rule (CPU only)."""
import argparse
import csv
import io
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "outputs/lingbot_prune_correction"
LABEL = {
    "native": "原版 48 块", "shared": "旧共享矩阵", "typed": "分类型矩阵",
    "context": "分类型＋帧上下文", "state_dense": "按删层后输入重拟合（密集提交）",
    "state_sparse": "按删层后输入重拟合（稀疏提交）",
}
METRICS = ("ate", "rpe_r", "rpe_t", "depth_abs_rel", "point_nrmse")
FIELD_CHECKS = {
    "scored_frames": "scored_frames", "score_start": "score_start", "keys_before": "submitted_before_score",
    "keys_scored": "scored_submitted", "ordinary_scored": "scored_ordinary",
}


def name(c):
    if c["dataset"] == "waymo":
        return "Waymo " + c["scene"].split("_")[0].removeprefix("segment-")
    return c["dataset"] + " " + c["scene"]


def is_indoor(c):
    return c["dataset"] == "arkitscenes" or (c["dataset"] == "tartanair" and c["scene"].startswith("hospital_"))


def load_rows(protocol, metrics):
    cases = {c["index"]: c for c in protocol["cases"]}
    if len(cases) != 6 or set(protocol["arms"]) != set(LABEL):
        raise ValueError("The declared six-arm, six-clip screen does not match protocol.json")
    rows = {}
    for src in metrics:
        i, arm, rep = int(src["index"]), src["arm"], int(src["rep"])
        key = (i, arm, rep)
        if i not in cases or arm not in LABEL or rep < 0 or key in rows:
            raise ValueError(f"Invalid or duplicate case/arm/rep {key}")
        c = cases[i]
        if c["dataset"] != src["dataset"] or c["scene"] != src["scene"]:
            raise ValueError(f"Dataset or scene mismatch for {key}")
        for field, expected in FIELD_CHECKS.items():
            if int(src[field]) != c[expected]:
                raise ValueError(f"{key}: {field} differs from protocol.json")
        entry = {"scored_frames": c["scored_frames"], "seconds": float(src["seconds"]), "fps": float(src["fps"])}
        if not math.isfinite(entry["seconds"]) or entry["seconds"] <= 0 or not math.isclose(
            entry["fps"], entry["scored_frames"] / entry["seconds"], rel_tol=1e-6):
            raise ValueError(f"Invalid timing {key}")
        for m in METRICS:
            has_gt = c["dataset"] != "kitti" or m not in ("depth_abs_rel", "point_nrmse")
            raw = src[m]
            if bool(raw) != (rep == 0 and has_gt):
                raise ValueError(f"{key}: wrong presence/absence of {m}")
            if raw:
                val = float(raw)
                if not math.isfinite(val) or val < 0 or (arm == "shared" and val == 0):
                    raise ValueError(f"{key}: invalid {m} value {val}")
                entry[m] = val
        rows[key] = entry
    return cases, rows


def fps(rows, arm, points):
    sample = [rows[i, arm, rep] for i, rep in points]
    return sum(r["scored_frames"] for r in sample) / sum(r["seconds"] for r in sample)


def gmean(values):
    if 0 in values:
        return 0
    return math.exp(sum(math.log(v) for v in values) / len(values))


def summarize(protocol, metrics):
    cases, rows = load_rows(protocol, metrics)
    missing = [[i, arm] for i in cases for arm in LABEL if (i, arm, 0) not in rows]
    info = {"complete": not missing, "expected": len(cases) * len(LABEL), "completed": 36 - len(missing),
            "missing_rep0": missing, "repeat_rows": sum(rep > 0 for _, _, rep in rows)}
    if missing:
        return info
    groups = {"all": list(cases), "kitti": [i for i,c in cases.items() if c["dataset"] == "kitti"],
              "indoor": [i for i,c in cases.items() if is_indoor(c)]}
    repeats = sorted({(i,rep) for i,_,rep in rows if rep})
    primary = [(i,0) for i in cases]
    scores = {}
    paired = []
    for arm in LABEL:
        pairs = {i: {} for i in cases}
        for i, c in cases.items():
            base, r = rows[i,"shared",0], rows[i,arm,0]
            vals = {"arm": arm, "index": i, "dataset": c["dataset"], "scene": c["scene"],
                    "scored_frames": c["scored_frames"], "seconds": r["seconds"], "fps": r["fps"]}
            for m in METRICS:
                if m in base:
                    ratio = r[m] / base[m]
                    pairs[i][m] = ratio
                    vals[m] = r[m]
                    vals[m+"_ratio"] = ratio
            paired.append(vals)
        result = {}
        for group, ids in groups.items():
            result[group] = {m:gmean([pairs[i][m] for i in ids if m in pairs[i]]) for m in METRICS
                             if any(m in pairs[i] for i in ids)}
            result[group]["wins"] = [i for i in ids if pairs[i]["ate"] < 1]
            result[group]["count"] = len(ids)
        result["fps"] = fps(rows, arm, primary)
        result["fps_ratio"] = result["fps"] / fps(rows, "shared", primary)
        # Match the repeat arm with shared on exactly the same clip and pass.
        common = [(i,rep) for i,rep in repeats if (i,arm,rep) in rows and (i,"shared",rep) in rows]
        result["repeat"] = []
        for rep in sorted({rep for _,rep in common}):
            points = [(i,r) for i,r in common if r == rep]
            first = [(i,0) for i,_ in points]
            result["repeat"].append({"rep":rep, "case_ids":[i for i,_ in points],
                "repeat_fps":fps(rows,arm,points), "repeat_vs_shared":fps(rows,arm,points)/fps(rows,"shared",points),
                "first_fps":fps(rows,arm,first), "first_vs_shared":fps(rows,arm,first)/fps(rows,"shared",first)})
        all_ = result["all"]
        result["eligible"] = arm not in ("native", "shared")
        result["gates"] = {
            "ATE ≤0.95": all_["ate"] <= .95, "ATE 至少 4 胜": len(all_["wins"]) >= math.ceil(2*len(cases)/3),
            "KITTI 至少 1 胜": bool(result["kitti"]["wins"]), "室内至少 1 胜": bool(result["indoor"]["wins"]),
            "旋转 RPE ≤1.05": all_["rpe_r"] <= 1.05, "深度 AbsRel ≤1.05": all_["depth_abs_rel"] <= 1.05,
            "FPS ≥0.95": result["fps_ratio"] >= .95,
        }
        result["pass"] = result["eligible"] and all(result["gates"].values())
        scores[arm] = result
    passing = [arm for arm in LABEL if scores[arm]["pass"]]
    info.update(scores=scores, selected=min(passing,key=lambda arm:scores[arm]["all"]["ate"]) if passing else None,
                groups=groups, depth_ids=[i for i in cases if "depth_abs_rel" in rows[i,"shared",0]], paired=paired)
    return info


def report(s, cases):
    scores, winner = s["scores"], s["selected"]
    lines = ["# LingBot-Map v2 删 8 块的流式校正对照", ""]
    if winner:
        w = scores[winner]
        lines += [f"**{LABEL[winner]}达到完整 KITTI 复测门槛。** 相对旧共享矩阵，六个片段的 ATE 几何平均变化为 "
                  f"{(w['all']['ate']-1)*100:+.1f}%，{len(w['all']['wins'])}/6 个片段改善。推理速度为 "
                  f"{w['fps']:.2f} FPS，旧共享为 {scores['shared']['fps']:.2f} FPS。相对完整原版，入选方案的 ATE 比值为 "
                  f"{w['all']['ate']/scores['native']['all']['ate']:.3f}，推理速度为 {w['fps']/scores['native']['fps']:.3f} 倍。"]
    else:
        lines += ["**本轮四种校正均未达到预先约定的完整 KITTI 复测门槛。**"]
    lines += ["", "固定删去第 13–14、17–22 块，输入为 512×288。所有帧运行同一删层策略，位姿与深度由原输出头生成。"
              "每个模型计分 "+str(sum(c["scored_frames"] for c in cases))+" 帧。速度按总帧数除以总推理秒数计算。GPU 输入已预载，计时含校正与双输出头。", "",
              "各误差列按片段等权，对各自旧共享矩阵取比值后求几何平均，越小越好。深度和点误差覆盖有真值的 "
              +str(len(s["depth_ids"]))+" 个片段。点误差为同像素相机坐标的归一化 RMSE。", "",
              "| 校正 | ATE 比 | 改善片段 | KITTI ATE 比 | 室内 ATE 比 | 旋转 RPE 比 | 平移 RPE 比 | 深度 AbsRel 比 | 点误差比 | FPS |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, r in scores.items():
        a = r["all"]
        lines.append(f"| {LABEL[arm]} | {a['ate']:.3f} | {len(a['wins'])}/6 | {r['kitti']['ate']:.3f} | "
                     f"{r['indoor']['ate']:.3f} | {a['rpe_r']:.3f} | {a['rpe_t']:.3f} | {a['depth_abs_rel']:.3f} | "
                     f"{a['point_nrmse']:.3f} | {r['fps']:.2f} |")
    typed, ctx = scores["typed"], scores["context"]
    dense, sparse = scores["state_dense"], scores["state_sparse"]
    lines += ["", "## 增益来自哪里", "",
              "在 18 个留出场景的教师特征上，分类型矩阵使两段特殊 token 更新的归一化误差分别下降约 60% 和 67%。"
              f"放回连续推理，分类型相对旧共享的 ATE 变化为 {(typed['all']['ate']-1)*100:+.1f}%。"
              f"在分类型基础上再加帧上下文，ATE 变化为 {(ctx['all']['ate']/typed['all']['ate']-1)*100:+.1f}%，"
              f"吞吐变化为 {(ctx['fps']/typed['fps']-1)*100:+.1f}%。", "",
              "另两组保留共享矩阵的形状与第一段权重，改用前段已经删过的网络实际产生的输入校准第二段。"
              f"密集提交和稀疏提交两种校准方式，相对旧共享的 ATE 分别变化 {(dense['all']['ate']-1)*100:+.1f}% "
              f"和 {(sparse['all']['ate']-1)*100:+.1f}%。两组均使用相同的六个校准场景和目标帧。"
              "与旧校正相比，重拟合同时改变了第二段输入的来源、校准片段和历史长度，并以旧矩阵为起点。"
              "当前结果支持这套组合，单项改动各占多少仍待消融。"]
    lines += ["", "## 各片段 ATE（米）", "", "| 数据集 / 场景 | 帧数 | " + " | ".join(LABEL.values())+" |",
              "|---|---:|"+"---:|"*len(LABEL)]
    table = {(r["index"],r["arm"]):r for r in s["paired"]}
    for c in cases:
        lines.append(f"| {name(c)} | {c['scored_frames']} | "+
                     " | ".join(f"{table[c['index'],arm]['ate']:.4f}" for arm in LABEL)+" |")
    lines += ["", "室内包括两个 ARKitScenes 房间与 TartanAir 医院。Waymo 和两段 KITTI 属于室外。六个场景均在原校准数据以外，"
              "曾用于项目验证。每个片段各自做一次 Sim(3) 对齐。", "", "## 完整 KITTI 复测判定", ""]
    for arm, r in scores.items():
        if r["eligible"]:
            failed = [k for k,v in r["gates"].items() if not v]
            lines.append(f"- {LABEL[arm]}{'通过全部门槛。' if not failed else '未通过「'+'」「'.join(failed)+'」。'}")
    if any(s["scores"][arm]["repeat"] for arm in LABEL):
        lines += ["", "## 同场景反序复测的吞吐", "",
                  "| 校正 | 重复轮次 | 配对片段编号 | 首轮 FPS | 反序 FPS | 反序 FPS / 旧共享 |",
                  "|---|---:|---|---:|---:|---:|"]
        for arm,r in scores.items():
            for repeat in r["repeat"]:
                lines.append(f"| {LABEL[arm]} | {repeat['rep']} | {', '.join(map(str,repeat['case_ids']))} | "
                             f"{repeat['first_fps']:.2f} | {repeat['repeat_fps']:.2f} | {repeat['repeat_vs_shared']:.3f} |")
    lines += ["", "[逐片段位姿、深度及速度](paired_stream.csv) · [预注册判据](stream_decision.md) · "
              "[离线特征恢复对照](feature_report.md) · [原始测量](stream/metrics.csv) · [计时环境](stream/runtime.json)"]
    return "\n".join(lines)+"\n"


def atomic(path, content):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(content)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT, help="Directory containing stream/{protocol.json,metrics.csv}")
    args = ap.parse_args()
    stream = args.root/"stream"
    protocol = json.loads((stream/"protocol.json").read_text())
    metrics = stream/"metrics.csv"
    with io.StringIO(metrics.read_text() if metrics.exists() else "") as src:
        result = summarize(protocol, csv.DictReader(src))
    print(f"Primary stream rows: {result['completed']}/{result['expected']}; repeat timing rows: {result['repeat_rows']}")
    if not result["complete"]:
        return 3
    f = io.StringIO()
    writer = csv.DictWriter(f,["arm","index","dataset","scene","scored_frames","seconds","fps"]+
                           [field for m in METRICS for field in (m,m+"_ratio")])
    writer.writeheader()
    writer.writerows(result["paired"])
    atomic(args.root/"paired_stream.csv",f.getvalue())
    atomic(args.root/"report.md",report(result,protocol["cases"]))
    atomic(args.root/"decision.json",json.dumps({k:v for k,v in result.items() if k!="paired"},
                                               indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    print("Selected candidate:",result["selected"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
