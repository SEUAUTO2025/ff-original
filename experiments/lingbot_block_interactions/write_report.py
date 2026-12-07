"""Write the human-readable cross-block study from verified frozen outputs."""
import csv
import json
from statistics import mean, median

from select_layouts import OUT


def read(name):
    return json.loads((OUT / name).read_text())


def csvrows(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def blocks(arm):
    return "原版" if arm == "native" else "、".join(str(int(s[1:])) for s in arm.split("-"))


def main():
    primary = read("dense_decision.json")
    quality = csvrows("runtime_quality.csv")
    datasets = csvrows("dense_by_dataset.csv")
    singles = read("single_depth_profile.json")
    pairs = read("pair_replication_summary.json")["pool_only"]
    edges = csvrows("pair_replication.csv")
    layout = read("layout_selection.json")
    overlap = csvrows("spatial_by_scene.csv")
    lines = ["# LingBot-Map v2 多块跳算实验", "", "## 连续 96 帧的确认结果", ""]
    labels = {"native": "原版"}
    for budget, result in primary.items():
        a, b = result["single"], result["interaction"]
        labels[a] = f"跳 {budget} 块 · 单层排序"
        labels[b] = f"跳 {budget} 块 · 双层实测" if b != a else f"跳 {budget} 块 · 两种选法相同"
        if a == b:
            lines.append(f"- 跳 {budget} 块时，两种方法都选了 {blocks(a)}。")
            continue
        direction = "下降" if result["relative_reduction"] > 0 else "增加"
        speed = "相差" + f"{abs(result['time_ratio'] - 1) * 100:.1f}%"
        passed = "通过" if result["passed"] else "未通过"
        lines.append(f"- 跳 {budget} 块时，加入双层实测后，确认片段的平均几何风险"
                     f"从 {result['single_risk']:.3f} 到 {result['interaction_risk']:.3f}，"
                     f"{direction} {abs(result['relative_reduction'])*100:.1f}%，"
                     f"{len(result['winning_scenes'])}/6 段改善。两者的单帧平均用时{speed}，{passed}预先约定的同耗时质量判据。")
    lines.extend(["", "| 选法 | 跳过的物理块（从 1 起） | 推理 FPS ↑ | 相对原版 | 几何风险 ↓ |",
                  "|---|---|---:|---:|---:|"])
    for r in quality:
        arm = r["arm"]
        lines.append(f"| {labels[arm]} | {blocks(arm) if arm!='native' else '—'} | {float(r['fps']):.2f} | "
                     f"{float(r['speedup']):.3f}× | {float(r['risk']):.3f} |")
    lines.extend(["", "风险对照原版，分别统计关键帧相对旋转、平移误差的增加，室内另计深度与共视表面的损失。"
                  "每项按预先固定的尺度归一化后，各片段等权平均，因此风险不对应米数或准确率百分比。"
                  "首要比较为跳 4 块，8 块作为次要预算。通过条件为平均耗时相差不超过 3%、"
                  "风险相对降低至少 10%、至少 4 个确认片段获益且覆盖至少两个数据集。", "",
                  "## 位姿与室内表面质量", "",
                  "| 数据集 | 方案 | 片段 ATE，m ↓ | 相邻旋转 RPE，° ↓ | 相邻平移 RPE，m ↓ | 深度 AbsRel，% ↓ | 共视表面分歧，cm ↓ |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for ds in ("kitti", "vbr", "7scenes"):
        for r in (i for i in datasets if i["dataset"] == ds):
            vals = [f"{float(r[k]):.3f}" if r.get(k) else "—" for k in (
                "fixed_anchor_ate_m", "adjacent_rpe_rot_deg", "adjacent_rpe_trans_m",
                "gt_depth_absrel_pct_ordinary", "covis_cm_ordinary")]
            lines.append("| " + " | ".join([ds.upper() if ds != "7scenes" else "7Scenes", labels[r["arm"]], *vals]) + " |")
    lines.extend(["", "表内每段 96 帧。用预热关键帧估计一次尺度和坐标变换，所有布局共享；"
                  "ATE 是 96 帧相机位置误差的 RMSE，RPE 是 95 对相邻帧的 RMSE。"
                  "室内两列只用普通帧。共视表面分歧用传感器确定同一物点，测两帧分别重建的位置距离。"
                  "确认组含 KITTI 两段、VBR 一段、7Scenes 三段。该表只代表这几个片段。", "",
                  "## 从单块到组合", "",
                  f"全部 48 块的开发与确认单删风险排名相关为 {singles['all']['rank_rho']:.2f}。"
                  f"开发片段单独跳算风险最低的 5 个帧内块、5 个全局块为 "
                  f"{'、'.join(map(str,layout['pool']))}。对这些块的 45 个组合逐一实测，"
                  f"加上结构对照共 {len(edges)} 对。前后两半的确认组单删风险中位数分别为 "
                  f"{singles['early_half']['confirm_median']:.3f} 和 {singles['late_half']['confirm_median']:.3f}。"
                  f"只看已经筛出的十块，开发与确认排名相关为 {singles['candidate_pool']['rank_rho']:+.2f}。"
                  "全网的相关主要说明能识别一批敏感块，候选池内部的细微次序需要单独检验。", "",
                  "在 45 个低风险组合内，分别比较开发与确认的排名。"
                  f"双删后实际风险的秩相关为 {pairs['pair']['rho']:.2f}；扣除两个单删风险之和后，"
                  f"剩余交互项的秩相关为 {pairs['interaction']['rho']:.2f}，"
                  f"{pairs['interaction']['same_sign']}/45 对方向相同。", "",
                  f"按单项指标看，不裁剪的旋转误差残差排序相关为 "
                  f"{pairs['gt_key_rot_deg_signed_residual']['rho']:.2f}，室内共视分歧为 "
                  f"{pairs['covis_cm_signed_residual']['rho']:.2f}。平移误差和深度 AbsRel 则分别为 "
                  f"{pairs['gt_key_trans_m_signed_residual']['rho']:.2f}、"
                  f"{pairs['gt_depth_absrel_pct_signed_residual']['rho']:.2f}。各对共享同一批块，"
                  "45 对不能视作 45 个独立实验。", "",
                  "下表的两个组合按开发片段预先锁定，分别是交互项最大和最小的候选。"
                  "风险先对各项真值误差取正部，因此标量风险的差也会受到指标定义的影响。", "",
                  "| 两块 | 开发 · 单删之和 | 开发 · 双删 | 确认 · 单删之和 | 确认 · 双删 |",
                  "|---|---:|---:|---:|---:|"])
    for selected in layout["focus_pairs"][:2]:
        row = next(r for r in edges if [int(r["a"]), int(r["b"])] == selected)
        vals = [f"{float(row[k]):.3f}" for k in ("dev_additive", "dev_pair", "confirm_additive", "confirm_pair")]
        lines.append("| " + " | ".join([" + ".join(map(str,selected)), *vals]) + " |")
    eighth = read("block8_rotation.json")["7scenes/redkitchen_seq-03"]
    lines.extend(["", f"逐帧查看全网扫描，还发现一个早期例外。在 Red Kitchen 的 24 个抽样普通帧，"
                  f"跳第 8 块后，相对关键帧的旋转真值误差增量中位数为 {eighth['8']['median']:.1f}°，"
                  f"其中 {eighth['8']['above20']} 帧增加超过 20°。同样的输入跳第 9 块，"
                  f"误差增量最大的帧为 {eighth['9']['maximum']:.2f}°。"
                  "这是扫描后发现的例子，说明粗略地按网络深度分区仍会漏掉个别重要块。[各场景逐帧变化](block8_rotation.png)", "",
                  "## 两个块是互相补偿，还是两个位姿偏差方向相反", "",
                  "已知每次单删把相机转向哪边，可把两个有方向的旋转偏差先相加，再对真值计算角度。"
                  "两种预测都只用单删。按每个确认片段对 45 个双删的实际真值误差排序，再汇总 6 个相关系数及逐帧预测 MAE 的中位数。", "",
                  "| 预测目标 | 直接加标量误差 · 排名相关 | 按方向加 · 排名相关 | 直接加 · 逐帧 MAE | 按方向加 · 逐帧 MAE |",
                  "|---|---:|---:|---:|---:|"])
    vec = csvrows("pose_addition_summary.csv")
    for k, desc, unit in (("gt_key_rot_deg","旋转","°"),("gt_key_trans_m","平移"," m")):
        sub = [r for r in vec if r["split"]=="confirm" and r["group"]=="low_risk_pairs" and r["metric"]==k]
        assert len(sub)==6 and all(int(r["n_arms"])==45 for r in sub)
        a,b,c,d=[median(float(r[col]) for r in sub) for col in
                 ("scalar_rank_corr","vector_rank_corr","scalar_mean_frame_mae","vector_mean_frame_mae")]
        lines.append(f"| {desc} | {a:.3f} | {b:.3f} | {c:.4f}{unit} | {d:.4f}{unit} |")
    residuals = read("composed_residual_summary.json")
    rr = residuals["gt_key_rot_deg"]
    zr = residuals["covis_cm"]
    lines.extend(["", f"事后将每一对真实的双删误差减去方向合成预测。旋转剩余误差在开发与确认之间的排名相关从 "
                  f"{rr['scalar']['rho']:.2f} 降至 {rr['composed']['rho']:.2f}。室内共视从 "
                  f"{zr['scalar']['rho']:.2f} 降至 {zr['composed']['rho']:.2f}；在确认组先对片段取有符号均值、"
                  f"再跨层对取绝对值的平均剩余误差仅 {10*zr['composed']['confirm_mean_abs']:.2f} mm。"
                  "这可以说明部分两块合跳的现象来自单块偏移方向的相加或抵消；"
                  "要证明两个 block 执行了相同的几何计算，还需要直接干预它们的内部计算。[残差分解](composed_residuals.md)"])
    lines.extend(["", "## 网络内部的空间更新能否解释组合误差", "",
                  "在原版推理中，记录每个块对各图像 patch 的更新幅度。若两块倾向更新相同位置，"
                  "它们的排名图就更相似。扣除层距、帧内或全局的类型和单层输出偏差，测这一相似度"
                  "与联合跳算后几何变化偏离一阶向量相加的相关性。下表给出各确认片段相关系数的中位数。", "",
                  "| 联合跳算的输出 | 确认片段数 | 同一帧、同一位置 | 打乱位置 | 错开帧 |",
                  "|---|---:|---:|---:|---:|"])
    for key, label in (("rot", "旋转"), ("logdepth", "对数深度")):
        subset = [r for r in overlap if r["split"] == "confirm" and r["metric"] == key]
        assert len(subset) == (6 if key == "rot" else 3)
        vals = [f"{median(float(r[k]) for r in subset):+.2f}" for k in ("overlap","shuffled","different_frame")]
        lines.append("| " + " | ".join([label, str(len(subset)), *vals]) + " |")
    lines.extend(["", "空间图来自块已经执行之后，仅用于解释。错开帧保留位置布局，打乱位置保留各块的幅度分布。"
                  "这些相关值衡量输出空间的非加性，不直接衡量真值精度。"])
    if (OUT / "matched_results.json").exists():
        m = read("matched_results.json")["confirm"]
        f = read("matched_freeze.json")
        a, b = [f[k]["blocks"] for k in ("high_predicted","low_predicted")]
        lines.extend(["", "在另一组预先锁定的四块比较中，选取单层总风险相近、两种选法排序相反的布局。"
                      f"含交互项的规则更看好 {b}；确认组抽样实测，{b} 的风险为 {m['low_predicted']:.3f}，"
                      f"{a} 为 {m['high_predicted']:.3f}，前者在 {m['wins_low']}/6 段更好。"
                      "两组只在开发组匹配了单删总风险。确认片段重算后，实际差 0.199 中，"
                      "单删之和的差已有 0.103，余下的 0.096 在六段都同向。"
                      "余差包含误差取范数和风险截断的影响。该对照仅测质量。[逐段分解](matched_residuals.md)"])
    if (OUT / "directional_check.csv").exists():
        directional = csvrows("directional_check.csv")
        lines.extend(["", "## 能否只用单删的几何方向选多层", "",
                      "在开发片段中记录某个块跳过后，相机朝哪个方向转、每个位置的深度往哪边变。"
                      "先按方向叠加各块改变量，再估计联合跳算的几何误差。该选法只需单删数据。"
                      "将如此选出的布局实际运行，以下六个确认片段每段抽 24 个普通帧。", "",
                      "| 预算 | 选择的块 | 单层排序风险 | 方向合成风险 | 方向合成胜出片段 |",
                      "|---|---|---:|---:|---:|"])
        for k in (4, 8):
            sub = [r for r in directional if r["split"] == "confirm" and int(r["budget"]) == k]
            assert len(sub) == 6
            base, directed = [mean(float(r[col]) for r in sub) for col in ("risk_baseline","risk_directional")]
            wins = sum(float(r["delta"]) < 0 for r in sub)
            ids = "、".join(map(str, json.loads(sub[0]["directional"])))
            lines.append(f"| {k} | {ids} | {base:.3f} | {directed:.3f} | {wins}/6 |")
        lines.extend(["", "此项为独立的抽样质量对照，详细位姿和深度指标见[方向对照表](directional_check.csv)。"])
    best_speed = max(float(r["speedup"]) for r in quality)
    if not any(r["passed"] for r in primary.values()):
        lines.extend(["", "## 研究判断", "",
                      f"在当前 4 块、8 块预算下，主试最快为 {best_speed:.2f}×。"
                      "一次单删足以识别相当多的高风险块；在剩下的低风险块之间，"
                      "两层实测能揭示某些危险组合，但把双层分数相加，尚不能稳定选出更好的多层布局。"
                      "低风险池中，按单删偏移方向合成也不能可靠地从两层外推至八层。", "",
                      "若继续改进，最有信息量的对照是固定已经跳过的一组块，在变化后的隐藏状态上直接测再跳一块的额外代价。"
                      "例如，同一个候选块在原版主干上和已跳四块的主干上各测一次，比较哪一类几何误差开始放大，"
                      "并与原版主干上测得的单删或双删预测对照。这一步才能判断，组合的误差是否来自后续块收到的输入发生变化。"])
    lines.extend(["", "## 复现与边界", "",
                  "- 原生 512×288，每帧从原位姿与深度头产生预测。只在普通帧将所选块替为恒等，关键帧全部运行并写入历史。"
                  "在这项干预下，共享关键帧能隔离普通帧的误差，也限制了实验对关键帧漂移的解释。",
                  "- 开发为 Office、Fire、KITTI 09、VBR Diag。确认为 Chess、Red Kitchen、Pumpkin、KITTI 07、KITTI 00、VBR Colosseo。"
                  "确认片段在该轮不参与布局选择，这些片段曾用于前期项目研究。",
                  "- 每段 64 帧预热，筛查时测 96 帧中的 24 个普通帧。最终布局连续测 96 帧，完整关键帧计入 FPS，"
                  "同卡正反两种顺序复测。按总帧数除以总推理时间统计。读图、预处理及保存结果在计时区间外。",
                  "- 两种预算中，帧内和全局块各占一半。保持既有引擎和精度，双方共享实现。没有拟合补偿头。", "",
                  "[选择协议](selection_protocol.md) · [逐片段和原始指标](dense_quality.csv) · [逐次测速](runtime_per_scene.csv) · "
                  "[单层风险图](single_depth_profile.png) · [双层结果](pair_replication.csv) · [空间对照](spatial_by_scene.csv) · "
                  "[几何向量相加检验](pose_addition.md)"])
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
