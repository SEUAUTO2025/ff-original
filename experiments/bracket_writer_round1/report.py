import csv, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/write_value_round1/bracket"
lookup = lambda key: json.loads((OUT / key).read_text())
chosen = lookup("frozen.json")["chosen"]
scope = lookup("long_gate.json")
rows = list(csv.DictReader((OUT / "metrics.csv").open()))
future = list(csv.DictReader((OUT / "after_repair.csv").open()))
index = {(r["split"], r["seq"], r["policy"]): r for r in rows}

docs = [
    "# 向后补全历史写入",
    "",
    f"保留原始 Uniform320 写历史时刻，所有方法均沿用由完整序列长度预先确定的时刻表。初始化 8 帧后交替做原生写入和匹配写入。在匹配写入 T 先插入临时的特殊 token 和相机状态。下一次原生写入 B 保持 T 的空间 KV 不可见，完成 B 输出后再尝试修复 T。已发出的结果从不修改。",
    "",
    f"3 个开发片段选中 `{chosen}`。下表是另 3 个保留片段，所有方法使用 512×288。时间包含匹配、回退、缓存修复及 GPU 同步，输入预先解码上卡，前 32 帧不计时。",
    "",
    "| 保留片段 | 策略 | FPS | 独立 Sim(3) ATE (m) | 共用 Sim(3) ATE (m) | RPE 旋转 (°) | 相对 Age4 深度差 (%) | 注册点云 F1@5cm (%) |",
    "|---|---|---:|---:|---:|---:|---:|---:|",
]


def num(r, k, n=3):
    return format(float(r[k]), f".{n}f") if r[k] else "—"


labels = {
    "age4": "原始 Age4",
    "native_matched": "匹配输出＋真实历史",
    "nospatial": "延迟但永不补空间页",
    "delayedA": "延迟 A 单向",
    "delayedB": "延迟 B 单向",
    "project": "即时 A 投影",
    "oracle_patch": "延迟修复真实空间页（诊断）",
    "oracle_all": "延迟修复全部真实状态（诊断）",
}
seqs = sorted(set(r["seq"] for r in rows if r["split"] == "test"))
for seq in seqs:
    for mode in (
        "age4",
        "native_matched",
        "nospatial",
        "project",
        "delayedA",
        "delayedB",
        chosen,
        "oracle_patch",
        "oracle_all",
    ):
        r = index["test", seq, mode]
        docs.append(
            f"| {seq} | {labels.get(mode, mode)} | {num(r, 'fps', 2)} | {num(r, 'ate_m', 4)} | {num(r, 'ate_common_m', 4)} | {num(r, 'rpe_deg', 4)} | {num(r, 'depth_teacher_pct', 2)} | {num(r, 'f1_5cm', 2)} |"
        )
docs.extend(
    [
        "",
        "## 独立重复计时与修复后的误差",
        "",
        "| 片段 | 已接受轻写入 | 第一次修复所在帧 | 相对 Age4 的两次速度比 | 相对仅写特殊状态的两次速度比 | 修复后位置偏差（m），仅特殊 → 所选 | 修复后深度偏差（%），仅特殊 → 所选 |",
        "|---|---:|---:|---|---|---|---|",
    ]
)


def ratio(split, seq, target, base):
    return float(index[split, seq, target]["fps"]) / float(index[split, seq, base]["fps"])


for seq in seqs:
    key = seq.replace("/", "-")
    f = {
        v["policy"]: v
        for v in future
        if v["seq"] == key and v["split"] == "test" and v["role"] == "all_after"
    }
    z = index["test", seq, chosen]
    if not f:
        continue
    a, c = f["nospatial"], f[chosen]
    r1, r2 = ratio("test", seq, chosen, "age4"), ratio("paired", seq, chosen, "age4")
    r3, r4 = ratio("test", seq, chosen, "nospatial"), ratio("paired", seq, chosen, "nospatial")
    docs.append(
        f"| {seq} | {z['cheap']} | {a['first_repair']} | {r1:.3f}× / {r2:.3f}× | {r3:.3f}× / {r4:.3f}× | {num(a, 'position_vs_age4_m')} → {num(c, 'position_vs_age4_m')} | {num(a, 'depth_vs_age4_pct', 2)} → {num(c, 'depth_vs_age4_pct', 2)} |"
    )
docs.extend(
    [
        "",
        f"3 个片段上，所选方案相对仅特殊状态的共用坐标 ATE 几何均值为 {scope['geomean'][0]:.3f}×，深度偏差为 {scope['geomean'][1]:.3f}×。相对即时 A 投影共用坐标 ATE 为 {scope['geomean'][2]:.3f}×。相对原始 Age4 的模型与匹配链路速度为 {scope['geomean'][3]:.3f}×。{'通过' if scope['passed'] else '未通过'}预设的后续长片段筛选门槛。两个真实状态修复基线会在 T 额外运行一次原始模型，测速不能算作本方法收益。",
        "",
        "每个修复策略和仅特殊状态在首个 B 帧之前及 B 帧的位姿、内参、深度采样和决策均逐元素相等；表中的后续误差只覆盖第一个 B 之后的输出。共享坐标 ATE 探察本身的尺度及轨迹漂移；独立 Sim(3) ATE 允许每个方法重新拟合。",
    ]
)
(OUT / "report.md").write_text("\n".join(docs) + "\n")
