from pathlib import Path
import csv, json, numpy as np

out = Path(__file__).resolve().parents[2] / "outputs/write_value_round1/first_reader_bands"
rows = []
for d in sorted(out.iterdir()):
    if not d.is_dir():
        continue
    with np.load(d / "native_matched.npz") as f:
        P = f["poses"]
        D = f["depth"]
    scale = json.loads((d / "age4.json").read_text())["native_scale"]
    events = json.loads((d / "none.json").read_text())["first_reader_events"]
    if not len(events):
        continue
    dates = np.unique(np.array(events)[:, 1])
    ix = np.arange(len(P))
    for name in ["none", "shallow", "middle", "deep", "first_true_all"]:
        detail = json.loads((d / (name + ".json")).read_text())
        with np.load(d / (name + ".npz")) as z:
            p = z["poses"]
            depth = z["depth"]
        for key, ids in {
            "first_R": [dates[0]],
            "all_R": dates,
            "after_first_R": ix[ix >= dates[0]],
        }.items():
            ids = np.asarray(ids)
            rows.append(
                dict(
                    seq=d.name,
                    mode=name,
                    role=key,
                    frames=len(ids),
                    ATE_shared_m=detail["ate_common_m"],
                    RPE_deg=detail["rpe_rotation_deg"],
                    depth_residual_pct=100 * np.mean(abs(depth[ids] - D[ids]) / D[ids]),
                    pos_residual_m=scale
                    * np.sqrt(np.mean(((p[ids, :3, 3] - P[ids, :3, 3]) ** 2).sum(1))),
                )
            )
with (out / "metrics.csv").open("w") as f:
    w = csv.DictWriter(f, rows[0])
    w.writeheader()
    w.writerows(rows)
report = [
    "# 第一个读取时刻的分层真缓存干预",
    "",
    "所有特殊 token 和相机状态在首读之前恢复为真实值。仅在首个读取 R，允许真实 T 的 24 个层中指定的 8 层看到空间页，其余层从注意力归一化中完全排除该页。此后恢复完整真实 T。在每个片段固定同一组 R 帧，与相同匹配输出、真实 T 正常写入作为共同基准。该实验需要记录真实的 T，只报告机制诊断。",
    "",
    "| 片段 | 首读可见层 | 首读数量 | 对真实历史的位置 RMS（m） | 对真实历史的深度差（%） |",
    "|---|---|---:|---:|---:|",
]
for r in rows:
    if r["role"] == "all_R":
        report.append(
            f"| {r['seq']} | {r['mode']} | {r['frames']} | {r['pos_residual_m']:.4f} | {r['depth_residual_pct']:.3f} |"
        )
for result in out.glob("*/first_R_only.json"):
    d = result.parent
    main = out.parent / "interleaved" / "test" / d.name
    report += [
        "",
        "## Spagna 同一首读的单端对照",
        "",
        "取固定同网格 R，保持操作符和生效时刻一致，仅把 R 的权重从按时间插值设为 1。此组为普通推理。",
        "",
        "| 策略 | FPS | ATE 独立 / 共享 (m) | RPE旋转(°) | 对Age4深度差(%) |",
        "|---|---:|---|---:|---:|",
    ]
    for k, p in [
        ("Age4", main / "age4.json"),
        ("仅特殊", main / "nospatial.json"),
        ("A+R", main / "first_static.json"),
        ("仅 R", result),
    ]:
        z = json.loads(p.read_text())
        report.append(
            f"| {k} | {z['fps']:.2f} | {z['ate_local_sim3_m']:.4f} / {z['ate_common_m']:.4f} | {z['rpe_rotation_deg']:.3f} | {z['depth_delta_pct']:.3f} |"
        )
(out / "report.md").write_text("\n".join(report) + "\n")
