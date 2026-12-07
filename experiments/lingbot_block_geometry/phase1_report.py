import csv
from pathlib import Path

import numpy as np

OUT=Path(__file__).resolve().parents[2]/'outputs/lingbot_block_geometry'


def rows(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def main():
    frames=rows('conditional_frames.csv')
    assert len(frames)==784*6
    effects=rows('equal_energy/paired_equal_energy.csv')
    assert len(effects)==10
    role_effects=rows('roles38/paired_role_geometry.csv')
    assert len(role_effects)==25 and len({r['scene'] for r in role_effects})==10
    reports=[
        '# LingBot-Map v2 单块跳算：何时伤几何','',
        '在原生 512×288、相同精度下，对 7Scenes 五个房间、KITTI 三条道路序列、VBR 两条城市序列，各取连续 96 帧，之前另用 64 帧建立历史。按 1 起算选择物理块 9、10、23、24、37、38，奇数为帧内块，偶数为全局块。主干每次只把一个 block 替换为恒等，仍运行原位姿与深度头。10 个片段共 960 个测量帧，其中 784 个普通帧，全部候选共用原版关键帧和相同持久状态。','',
        '## 哪些块在本次样本里可优先考虑','',
        '旋转指标为相对最近已提交关键帧的旋转真值误差，列出普通帧上删块减原版的差。阈值在结果前确定，绝对差 ≤0.1° 计为变化小，增加 ≥0.3° 计为明显变差。室内的共视表面分歧指相同物理点用当前帧和最近关键帧分别重建后在共同坐标系下的距离。平移列是三个 KITTI 片段分别计算中位数后的范围。','',
        '| 物理块 | 旋转变化小 / 784 | 旋转明显变差 / 784 | 室内共视分歧增加 ≥2 cm / 360 | 室内共视分歧增量中位数，cm | KITTI 平移误差增量范围，m |',
        '|---:|---:|---:|---:|---:|---:|']
    for b in (9,10,23,24,37,38):
        sub=[r for r in frames if int(r['block'])==b]
        rot=np.array([float(r['gt_key_rot_delta_deg']) for r in sub])
        cov=np.array([float(r['covis_delta_cm']) for r in sub if r['covis_delta_cm']])
        kt={r['scene'] for r in sub if r['scene'].startswith('kitti/')}
        trans=[np.median([float(r['gt_key_trans_delta_m']) for r in sub if r['scene']==scene]) for scene in kt]
        reports.append(f'| {b} | {(abs(rot)<=.1).sum()} | {(rot>=.3).sum()} | {(cov>=2).sum()} | {np.median(cov):+.2f} | {min(trans):+.3f} 至 {max(trans):+.3f} |')
    reports+=['','在六个所测块中，第 10 块的单独跳算对位姿旋转和室内表面影响都小。第 37、38 块在室内每个普通帧都增加了至少 2 cm 的共视分歧。室外也要看平移，旋转真值偶有改善仍可能伴随米级平移恶化。单块结果不能相加。','',
        '## 同一层、近似相同更新幅度','',
        '示例取确认序列 KITTI 07，第 37 块。原始帧 721、749 都在最近关键帧后一帧，patch 相对更新 RMS 分别为 0.740 和 0.748。跳算后的旋转真值误差增量分别为 +0.740° 和 −0.061°；同两帧的平移误差增量分别为 +1.59 m 和 +2.78 m。该配对表明相近的更新幅度并不确定旋转后果，同时说明单看旋转不足以判断是否可跳。','',
        '按同片段、同块、相同关键帧后间隔、历史提交数差 ≤8、真实更新幅度差 ≤5% 的约束，得到 2,098 个不重复使用同一块帧样本的配对。对第 24 块，六个确认片段共 218 对；当前帧的更新方向离最近关键帧更远时，GT旋转误差增量在三个片段中位数上升、三个下降，中位数接近零。更新方向用到了本层的实际输出，只作解释。所有配对见 [direction_pairs.csv](direction_pairs.csv)。','',
        '## 跳算前能否预判','',
        '预先指定的主例是第 24 块。候选分数为进入该块前图像 patch 的空间结构占比。控制更新幅度、距关键帧的间隔和提交数后，它与真值旋转误差增量的开发方向仅在 1/6 个确认片段复现，确认段有向相关中位数 −0.18。与“偏离原版多少”的相关方向虽在 6/6 段一致，中位也仅 +0.13。GT 共视分歧相关中位 +0.01。该指标未通过预先设定的标准。','',
        '## 同样多的跳算，在相邻普通帧上怎样安排','',
        '从实际生成的原版与干预位姿精确重组两种决策。沿用选择时，相邻两帧以各一半概率同时执行或同时跳；切换时以各一半概率只跳前帧或只跳后帧。每帧的输出分布和期望跳算次数相同，衡量相邻运动相对 GT 的 RMS 误差。六个确认片段的六个 block 中，切换在 36/36 个片段与块组合上增加了旋转和平移误差。跨片段的额外旋转代价中位数为 #10 +0.004°、#24 +0.020°、#37 +0.963°、#38 +2.154°。第 38 块的两个普通帧连续一起跳时，方向偏差部分抵消；关键帧仍完整运行，绝对位姿或共视表面仍可能有很大误差。该对照不产生独立 FPS。','',
        '## 第 24 块的同帧等幅度干预','',
        '另把 patch 更新分为所有位置共享的均值，以及每个位置偏离均值的部分。在同一帧分别去掉相同范数的两种更新，保留全部特殊 token。以下比较单位均为“去空间差异”减“去共同更新”，先逐帧相减，再取片段中位数。','',
        '| 量 | 差值为正的片段 | 片段差值范围 |','|---|---:|---:|']
    for col,label in [('rotation_shift_deg','相对原版的旋转偏差，°'),('gt_key_rot_delta_deg','相对关键帧的旋转真值误差，°'),('covis_delta_cm','室内同表面分歧，cm'),('gt_depth_absrel_delta_pp','室内深度 AbsRel，百分点')]:
        key=col+'_paired_b02_minus_b01_median'
        vals=[float(r[key]) for r in effects if r.get(key,'')]
        reports.append(f'| {label} | {sum(v>0 for v in vals)}/{len(vals)} | {min(vals):+.4f} 至 {max(vals):+.4f} |')
    reports+=['','两分支保持每帧的总扰动能量相等；位置分布和通道方向可以不同。结果限于这一个 global block。空间均值属于网络特征，不能直接解释为相机坐标整体移动。','',
        '## 第 38 块，一次几何损伤来自哪组输出','',
        '第 38 块在单块扫描中表现出高敏感性，因此补做了探索性的角色归因。两臂执行相同完整前向，只改写该块的输出更新量。五个特殊 token 包含一个 camera token 和四个 register token。保留某组更新时，另一组 token 仍然进入后续网络，只将其本块更新置零。两臂干预的 token 数量及总能量不同。','',
        '| 7Scenes Chess：普通帧中位数 | 原版 | 只保 576 个图像 patch 更新 | 只保 5 个特殊 token 更新 | 整块跳过 |',
        '|---|---:|---:|---:|---:|']
    for field,label in [('gt_key_rot_deg','相对最近关键帧的旋转真值误差（°）'),('covis_cm','两视角共视表面分歧（cm）')]:
        r=next(z for z in role_effects if z['scene']=='7scenes/chess_seq-03' and z['metric']==field)
        reports.append('| '+label+' | '+' | '.join(f"{float(r[k]):.3f}" for k in ('native','remove_special_keep_patch','remove_patch_keep_special','whole_skip'))+' |')
    reports.append('')
    for field,label in [('gt_key_rot_deg','相对关键帧的旋转真值误差'),('covis_cm','共视表面分歧')]:
        selected=[r for r in role_effects if r['metric']==field]
        n=sum(float(r['advantage_keep_patch_over_keep_special'])>0 for r in selected)
        reports.append(f'在 {n}/{len(selected)} 个可评片段中，仅保留 patch 更新比仅保留特殊 token 更新有更小的{label}（逐帧配对差的片段中位数）。')
    reports+=['','参见[全部片段的角色归因](roles38/role_geometry.md)。该干预没有移除作为输入 K/V 的特殊 token，也没有减少实际运算。不能由这组数据推断单个 patch 的价值或单步执行速度。','',
        '## 数据与边界','',
        '[逐帧真值与原版偏差](per_frame.csv) · [逐片段汇总、ATE 与相邻帧 RPE](per_clip.csv) · [阈值敏感性](harm_by_clip.csv) · [上游状态对照](state_report.md) · [等预算跳算对照](skip_continuity/report.md) · [等能量对照](equal_energy/energy_geometry.md) · [几何评分口径](geometry_protocol.md) · [第 24 块分布图](block24_geometry.png)','',
        '统计单位是片段；相邻帧和同帧上的六种反事实均非独立样本。室内深度只覆盖有注册真值的采样像素，共视筛选偏向平滑且未遮挡的表面。KITTI、VBR 本轮仅核验位姿，没有验证室外点云或深度。这里只考察只读普通帧的单块干预，未修改写入历史的关键帧。本轮未测吞吐。']
    (OUT/'phase1.md').write_text('\n'.join(reports)+'\n')


if __name__=='__main__':
    main()
