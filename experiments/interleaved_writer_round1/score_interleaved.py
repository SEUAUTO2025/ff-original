import csv, json, importlib.util
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/write_value_round1/interleaved"
spec = importlib.util.spec_from_file_location(
    "motion_score_interleaved", ROOT / "experiments/motion_writer_round1/score.py"
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.DEST = OUT
for d in sorted(OUT.glob("*/7scenes-*")):
    if d.parent.name != "paired":
        m.score_scene(d)
m.tables()
rows = []
for folder in sorted(OUT.glob("*/*")):
    e = folder / "nospatial_events.json"
    base = folder / "native_matched.npz"
    if not folder.is_dir() or not e.exists() or not base.exists():
        continue
    events = np.array(json.loads(e.read_text())["events"])
    if not len(events):
        continue
    with np.load(base) as z:
        P = z["poses"]
        D = z["depth"]
    with np.load(folder / "nospatial.npz") as z:
        acts = z["actions"]
    scale = json.loads((folder / "age4.json").read_text())["native_scale"]
    n = len(P)
    ix = np.arange(n)
    first_B = events[0, 1]
    pre = np.zeros(n, dtype=bool)
    ends = np.isin(ix, events[:, 1])
    full = np.isin(acts, ["write", "refresh", "fallback", "failed_cheap_native"])
    first_read = np.zeros(n, dtype=bool)
    transient = np.zeros(n, dtype=bool)
    for a, b in events:
        pre[a:b] = True
    # A very late missing T can have a genuine read-only R even when the
    # sequence prefix ends before a next committed B.
    for a in np.flatnonzero(acts == "cheap"):
        candidates = np.flatnonzero(full & (ix > a))
        if len(candidates):
            first_read[candidates[0]] = True
            if acts[candidates[0]] in ("refresh", "fallback"):
                transient[candidates[0]] = True

    sets = {
        "first_R_after_T": first_read,
        "first_R_transient_only": transient,
        "first_B": ix == first_B,
        "all_B": ends,
        "between_T_and_B": pre,
        "all_ge_first_B": ix >= first_B,
        "native_ge_first_B": (ix >= first_B) & full,
    }
    for f in sorted(folder.glob("*.npz")):
        mode = f.stem
        with np.load(f) as z:
            pred = z["poses"]
            dep = z["depth"]
        for role, mask in sets.items():
            if not mask.any():
                continue
            truth = P[mask]
            out = pred[mask]
            d = dep[mask]
            dc = (out[:, :3, 3] - truth[:, :3, 3]) * scale
            gram = out[:, :3, :3].transpose(0, 2, 1).astype(float) @ truth[:, :3, :3].astype(float)
            rows.append(
                dict(
                    split=folder.parent.name,
                    sequence=folder.name,
                    policy=mode,
                    role=role,
                    frames=int(mask.sum()),
                    first_B=int(first_B),
                    position_m=float(np.sqrt(np.mean(np.sum(dc * dc, 1)))),
                    rotation_deg=float(
                        np.mean(
                            np.rad2deg(
                                np.arccos(
                                    np.clip((np.trace(gram, axis1=1, axis2=2) - 1) / 2, -1, 1)
                                )
                            )
                        )
                    ),
                    depth_pct=float(np.mean(np.abs(d - D[mask]) / D[mask]) * 100),
                    poses_bit_exact=int(np.all(pred[mask] == P[mask], axis=(1, 2)).sum()),
                    depth_bit_exact=int(np.all(d == D[mask], axis=(1, 2)).sum()),
                )
            )
with (OUT / "native_matched_residual.csv").open("w") as fp:
    w = csv.DictWriter(fp, rows[0])
    w.writeheader()
    w.writerows(rows)
chosen = json.loads((OUT / "frozen.json").read_text())["chosen"]
g = json.loads((OUT / "gate.json").read_text())
# Native teacher-to-itself depth deviation vanishes; this ratio is undefined.
g["vs_age4"][3] = None
(OUT / "gate.json").write_text(json.dumps(g, indent=2))

metrics = list(csv.DictReader((OUT / "metrics.csv").open()))
report = [
    "# 在原生端点读取前逐层修复已到达帧的历史",
    "",
    "在匹配写入 T 延迟写入空间 KV。下一次原生写入 B 运行到每个全局注意力层时，B 本层的真实 K/V 已经计算完成。在本层读取历史前，用左端点 A 与 B 本层的 K/V 估计 T 的历史空间页。帧图像按顺序到达，T 的预测已经发布，后续从不修改。原始 Uniform320 的写入时刻表沿用完整序列长度。真实状态控组需要执行并隐藏 T 的真实推理，单独用来检验缓存生效时刻。",
    "",
    f"开发数据选中 {chosen}。独立留出包含 KITTI 07、7Scenes redkitchen 和 VBR Spagna，固定原始写入日程并对每隔一次写入尝试使用匹配。下列时延包含匹配、回退和修复。",
    "",
    "| 片段 | 策略 | FPS | ATE 独立/共享 Sim(3)（m） | 相邻 RPE 旋转（°） | 深度偏差（%） | 点云 F1@5cm（%） |",
    "|---|---|---:|---|---:|---:|---:|",
]
for r in metrics:
    if r["split"] != "test":
        continue
    mode = r["policy"]
    if mode not in (
        "age4",
        "native_matched",
        "skip",
        "nospatial",
        "project",
        "before_A",
        "before_B",
        "first_visual",
        chosen,
    ):
        continue
    fmt = lambda k, n: format(float(r[k]), f".{n}f") if r[k] else "—"
    report.append(
        f"| {r['seq']} | {mode} | {fmt('fps', 2)} | {fmt('ate_m', 4)} / {fmt('ate_common_m', 4)} | {fmt('rpe_deg', 4)} | {fmt('depth_teacher_pct', 2)} | {fmt('f1_5cm', 2)} |"
    )
report += [
    "",
    "## 撤去匹配输出差异后的可恢复程度",
    "",
    "在相同当前帧匹配输出策略下，用立刻生效的真实缓存为参照。固定仅特殊状态版本的 B 帧集合，再衡量所有方法在这些原生 B 帧的偏差。",
    "",
    "| 留出片段 | 修复时机与内容 | B帧数 | B 位置 RMS（m） | B 相对深度差（%） | B 位姿逐元素相同帧数 |",
    "|---|---|---:|---:|---:|---:|",
]
for r in rows:
    if (
        r["split"] != "test"
        or r["role"] != "all_B"
        or r["policy"]
        not in (
            "nospatial",
            "oracle_all",
            "before_true_patch",
            "before_true_state",
            "before_true_all",
            "first_true_all",
            chosen,
        )
    ):
        continue
    report.append(
        f"| {r['sequence']} | {r['policy']} | {r['frames']} | {r['position_m']:.4f} | {r['depth_pct']:.2f} | {r['poses_bit_exact']} |"
    )
report += [
    "",
    f"候选相对不补空间页的共享坐标 ATE 比值为 {g['vs_nospatial'][0]:.3f}，深度误差比值为 {g['vs_nospatial'][3]:.3f}。相对即时单向投影，ATE 比值为 {g['vs_project'][0]:.3f}。相对 Age4 的速度为 {g['vs_age4'][4]:.3f}×。{'通过' if g['passed'] else '未通过'}预设的长片段门槛。",
]
report.extend(
    [
        "",
        "相同真实 T 的提前／延迟控制可单独测出生效时刻的影响。在可部署双端近似中，把右端从下一次写 B 换到首个只读 R 同时改变了右端图像和更新时间，二者的效应无法仅凭这个对照拆开。",
        "",
        "## 反向重复计时与追加长片段",
        "",
    ]
)
times = {(r["split"], r["seq"], r["policy"]): r for r in metrics}
report += ["| 保留片段 | 相对 Age4 两次速度比 | 相对不补空间页两次速度比 |", "|---|---:|---:|"]
for seq in sorted({r["seq"] for r in metrics if r["split"] == "paired"}):
    rr = lambda sp, k: float(times[sp, seq, chosen]["fps"]) / float(times[sp, seq, k]["fps"])
    report.append(
        f"| {seq} | {rr('test', 'age4'):.3f} / {rr('paired', 'age4'):.3f} | {rr('test', 'nospatial'):.3f} / {rr('paired', 'nospatial'):.3f} |"
    )
report += [
    "",
    "| 长片段 | 输入帧数 | 策略 | FPS | ATE 独立 / 共享 (m) | 深度偏差 (%) | 点云 F1@5cm (%) |",
    "|---|---:|---|---:|---|---:|---:|",
]
for r in metrics:
    if r["split"] != "long" or r["policy"] not in ("age4", "nospatial", "project", chosen):
        continue
    f1 = f"{float(r['f1_5cm']):.2f}" if r["f1_5cm"] else "—"
    report.append(
        f"| {r['seq']} | {r['frames']} | {r['policy']} | {float(r['fps']):.2f} | {float(r['ate_m']):.4f} / {float(r['ate_common_m']):.4f} | {float(r['depth_teacher_pct']):.2f} | {f1} |"
    )
report += [
    "",
    "## 每次轻写入的首位读取者",
    "",
    "| 片段 | 已完成 T→B 的次数 | R 早于下一次写 B 的次数 | T 至首位读者平均原始帧数 | T 至下一次写入平均原始帧数 |",
    "|---|---:|---:|---:|---:|",
]
for path in sorted(OUT.glob("*/*/nospatial_events.json")):
    if path.parent.parent.name == "paired":
        continue
    e = np.asarray(json.loads(path.read_text())["events"])
    if not len(e):
        continue
    with np.load(path.parent / "nospatial.npz") as z:
        acts = z["actions"]
    ids = np.flatnonzero(np.isin(acts, ["write", "refresh", "fallback", "failed_cheap_native"]))
    g = [(t, min(i for i in ids if i > t), b) for t, b in e]
    t, r, b = np.asarray(g).T
    report.append(
        f"| {path.parent.name} | {len(e)} | {(r < b).sum()} | {(r - t).mean():.1f} | {(b - t).mean():.1f} |"
    )
complete = []
for f in sorted(OUT.glob("*/*/first_reader_exactness.json")):
    z = json.loads(f.read_text())
    n = z["poses"]["total"]
    complete.append((n, min(v["exact"] for v in z.values())))
if complete:
    report += [
        "",
        f"在全部带首读真状态诊断的片段，{sum(x[1] for x in complete)}/{sum(x[0] for x in complete)} 帧的位姿、深度采样、内参及决策逐元素复现即写真历史。这只衡量缓存生效时刻。",
    ]
sp = {
    (r["policy"], r["role"]): r
    for r in rows
    if r["sequence"].startswith("vbr-spagna") and r["split"] == "test"
}
if ("before_true_all", "all_B") in sp:
    b = sp["before_true_all", "all_B"]
    r = sp["before_true_all", "first_R_transient_only"]
    a = sp["oracle_all", "all_B"]
    report += [
        "",
        f"Spagna 中，在 B 的前向前恢复真实 T，{b['poses_bit_exact']}/{b['frames']} 个 B 的位姿、{b['depth_bit_exact']}/{b['frames']} 个 B 的深度均与即写相同。此前先到的只读 R 已经输出，{r['poses_bit_exact']}/{r['frames']} 个 R 的位姿逐元素相同，其位置 RMS 为 {r['position_m']:.3f} m，深度差为 {r['depth_pct']:.2f}%。若等 B 输出后才恢复，B 自身的位姿也只有 {a['poses_bit_exact']}/{a['frames']} 帧相同。",
    ]
(OUT / "report.md").write_text("\n".join(report) + "\n")
