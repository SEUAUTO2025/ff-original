"""Refresh the paired clip tables from scored predictions only."""
import fcntl
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2] / 'outputs/lingbot2_target_speed'
METHOD = {
    'native': '原版 LingBot-Map v2',
    'tracking.lk_pnp': '关键帧重投影，严格 PnP',
    'tracking.lk_reanchor': '严格 PnP，回退时刷新跟踪参考',
    'robust.refresh': '空间一致性 PnP，回退时刷新跟踪参考',
    'epi.consensus': '空间一致性 PnP＋相邻 RGB 旋转融合',
    'epi.direction': '空间一致性 PnP＋相邻 RGB 旋转与平移方向融合',
    'epi.fast_direction': '空间一致性 PnP＋半分辨率相邻 RGB 位姿融合',
    'epi.planar_guard': '半分辨率相邻 RGB 位姿融合＋单应模型退化检测',
    'hybrid.geometry_320': '重投影＋新可见区域低分辨率补全',
    'roi.spatial': '重投影＋局部空间插值',
    'roi.features': '重投影＋局部冻结的视觉特征插值',
    'multiwarp.visible': '重投影＋第二个关键帧的可见表面',
    'grid.uniform_320': '逐帧 320 宽',
    'grid.uniform_384': '逐帧 384 宽',
    'grid.bracket_320': '完整关键帧＋320 宽只读帧＋位姿校正',
    'grid.bracket_256': '完整关键帧＋256 宽只读帧＋位姿校正',
    'grid.mixed_320': '完整关键帧＋320 宽只读帧',
    'anchor_grid.residual_320': '完整关键帧＋320 宽只读帧＋锚帧特征校正',
}


def read(path):
    return json.loads(path.read_text())


def section(split, sequence):
    base = ROOT / split / 'native' / sequence
    if not (base / 'quality.json').exists():
        return []
    reference = read(base / 'meta.json')
    truth = read(base / 'quality.json')
    ids = reference['raw_ids']
    lines = [
        f"## {sequence} · 第 {ids[0]}–{ids[-1]} 帧 · 路径 {truth['path_length_m']:.2f} m",
        '',
        f"256 帧中有 {len(reference['commit_ids'])} 帧写入持久记忆。表中速度倍率各自以同片段原版为基准。",
        '',
        '| 方案 | 推理 FPS（倍率） | 含读图 FPS（倍率） | 推理 P95 ms | 峰值显存 GiB | ATE m ↓ | 相邻平移 RPE m ↓ | 相邻旋转 RPE ° ↓ | F1@5cm % ↑ |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for key, name in METHOD.items():
        folder = ROOT / split / key / sequence
        if not (folder / 'quality.json').exists():
            continue
        data = read(folder / 'meta.json')
        if any(data[field] != reference[field] for field in ('raw_ids','warmup_start','commit_ids')):
            raise ValueError(f'Unpaired frames or keyframe schedule at {folder}')
        q = read(folder / 'quality.json')
        pose = q['pose']
        f1 = f"{q['depth']['cloud_trajectory_sim3']['f1_05_percent']:.2f}" if 'depth' in q else '—'
        fps, wall = data['fps'], data['with_io_fps']
        lines.append(
            f"| {name} | {fps:.2f}（{fps/reference['fps']:.2f}×） | {wall:.2f}（{wall/reference['with_io_fps']:.2f}×） "
            f"| {data['p95_ms']:.1f} | {data['peak_gib']:.2f} | {pose['ate_m']:.4f} "
            f"| {pose['rpe_translation_m']:.4f} | {pose['rpe_rotation_deg']:.3f} | {f1} |")
    return lines + ['']


def depth_checks():
    common = ROOT / 'common_keyframe_alignment.json'
    audit = ROOT / 'roi_paired_audit.json'
    if not common.exists() or not audit.exists():
        return []
    lines = [
        '## 室内点云的共同坐标系复核', '',
        '从原版关键帧中心拟合一次 Sim(3)，同片段的各方法共用这个坐标变换。下表比较原版和几何跟踪方案，避免每种方法独立拟合尺度造成分数波动。F1 阈值为 5 cm。', '',
        '| 场景 | 原版 F1 % | 几何跟踪 F1 % | 半分辨率位姿融合 F1 % | 局部特征补深度 F1 % |',
        '|---|---:|---:|---:|---:|',
    ]
    by_scene = {}
    for record in read(common):
        by_scene.setdefault(record['sequence'], {})[record['policy']] = record['f1_05_percent']
    for name, scores in by_scene.items():
        values = [f'{scores[key]:.2f}' if key in scores else '—' for key in ('native','robust.refresh','epi.fast_direction','roi.features')]
        lines.append('| ' + ' | '.join([name, *values]) + ' |')
    lines.extend(['', '## 局部修复区域的深度', '',
        '使用同一批有效真值像素和上述共同尺度，比较无局部修补、空间插值、冻结的局部视觉特征三种方法。下表为实际修复区的像素加权 AbsRel。样本数来自稀疏采样，分帧胜负以几何跟踪为基准。', '',
        '| 场景 | 有 GT 的修复像素 | 有 GT 的修复帧 | 几何跟踪 % ↓ | 空间插值 % ↓ | 视觉特征 % ↓ | 视觉特征改善 / 变差帧数 |',
        '|---|---:|---:|---:|---:|---:|---:|'])
    for clip in read(audit)['clips']:
        region = clip['regions']['repair_mask']
        methods = region['methods']
        values = []
        for key in ('robust.refresh','roi.spatial','roi.features'):
            error = methods[key]['absrel']
            values.append('—' if error is None else f'{100*error:.2f}')
        frames = methods['roi.features']['frames_absrel_vs_robust']
        lines.append('| ' + ' | '.join([clip['sequence'], str(region['gt_pixels']), str(region['frames_with_gt']), *values,
                                          f"{frames['lower']} / {frames['higher']}"]) + ' |')
    multi = ROOT / 'multiwarp_paired_audit.json'
    if multi.exists():
        lines.extend(['', '## 用更早的关键帧补充可见表面', '',
            '逐像素比较当前关键帧无法可靠提供深度、但可从较早关键帧重新观察到的区域。各方法在相同的有效真值像素上评分，整段点云仍共用原版关键帧坐标系。', '',
            '| 场景 | 有 GT 的修复像素 | 有 GT 的修复帧 | 几何跟踪 AbsRel % ↓ | 双关键帧 AbsRel % ↓ | 几何跟踪 F1 % ↑ | 双关键帧 F1 % ↑ |',
            '|---|---:|---:|---:|---:|---:|---:|'])
        for clip in read(multi)['clips']:
            region = clip['actual_multiwarp_repair']
            cloud = clip['whole_cloud_f1_05_percent']
            methods = ('robust.refresh','multiwarp.visible')
            errors = [region['methods'][key]['absrel'] for key in methods]
            cells = [clip['sequence'], str(region['gt_pixels']), str(region['frames_with_gt'])]
            cells.extend(f'{value*100:.2f}' if value is not None else '—' for value in errors)
            cells.extend(f'{cloud[key]:.2f}' for key in methods)
            lines.append('| ' + ' | '.join(cells) + ' |')
    return lines + ['']


def main():
    lines = [
        '# LingBot-Map v2 短片段加速实验', '',
        '在同一张 RTX PRO 6000 Blackwell 上逐个运行。每个片段从开始前 64 帧建立历史，随后连续评测 256 帧。关键帧按原仓库针对原序列长度的默认间隔选取。所有方法逐帧读取 RGB 并输出位姿、内参和原尺寸 512×288 深度及置信度。', '',
        '推理 FPS 含方法内部的 CPU 跟踪、GPU 计算和同步。含读图 FPS 另计磁盘读取、解码、预处理及传入 GPU。两者均不计写结果和离线评分。显存为 PyTorch 峰值已分配显存。每项速度为一次片段运行的平均吞吐量。', '',
        'ATE 和相邻帧 RPE 为片段轨迹 Sim(3) 对齐后的 RMSE。室内点云使用注册深度真值，稀疏抽样 64 帧，在轨迹对齐后计算 F1@5cm。评分包含重投影空洞的填充值。此处没有执行 ICP，分数只在同一片段同一列中比较。', '',
    ]
    for split, sequence in [('paired1','kitti/09'), ('paired1','7scenes/office'),
                            ('heldout1','kitti/10'), ('heldout1','7scenes/stairs'),
                            ('kitchen1','7scenes/redkitchen')]:
        lines.extend(section(split, sequence))
    lines.extend(depth_checks())
    target = ROOT / 'summary.md'
    tmp = target.with_suffix('.md.tmp')
    tmp.write_text('\n'.join(lines) + '\n')
    tmp.replace(target)


if __name__ == '__main__':
    # Queue workers for different splits can request a refresh simultaneously.
    with (ROOT / '.summary.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main()
