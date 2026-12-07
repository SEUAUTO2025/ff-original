"""Refresh the paired neural-region clip report from completed inference artifacts."""
import argparse
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from score_clip import BASE, backproject, centroids, registered_samples_for_image, sampled_pixels
from score import cloud_metrics, pose_score, sim3, transform


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'outputs/lingbot2_target_speed'
OUT = ROOT / 'outputs/lingbot2_neural_regions'
CLIPS = {
    'kitti/09': 'paired1', 'kitti/10': 'heldout1', '7scenes/office': 'paired1',
    '7scenes/stairs': 'heldout1', '7scenes/redkitchen': 'kitchen1',
}
BASELINES = ['native', 'grid.uniform_320', 'grid.uniform_384', 'grid.mixed_320']
COLUMNS = ['ATE m ↓', '相邻旋转 RPE ° ↓', '普通帧 AbsRel % ↓', '点云 F1@5cm % ↑',
           '推理 FPS ↑', '含读图 FPS ↑', '推理倍速 ↑', '峰值显存 GiB ↓']
DIGITS = [4, 4, 3, 2, 2, 2, 2, 2]


def read(path):
    return json.loads(path.read_text())


@lru_cache(maxsize=None)
def clip_data(seq):
    base = RAW / CLIPS[seq] / 'native' / seq
    meta = read(base / 'meta.json')
    manifest = read(BASE / 'data' / seq / 'manifest.json')
    raw = np.asarray(meta['raw_ids'])
    gt = np.load(manifest['gt'])[raw]
    return meta, manifest, raw, gt


@lru_cache(maxsize=None)
def depth_grid(seq):
    meta, manifest, raw, _ = clip_data(seq)
    offsets = np.arange(len(raw))
    selected = (offsets % 4) == ((offsets // 4) % 4)
    ids = raw[selected]
    _, _, u, v = sampled_pixels()
    truth = np.stack([registered_samples_for_image(manifest['images'][i], u, v) for i in ids])
    ordinary = ~np.isin(ids, meta['commit_ids'])
    return ids, offsets[selected], truth, ordinary


@lru_cache(maxsize=None)
def reference_cloud(seq):
    _, _, _, gt = clip_data(seq)
    _, indices, truth, _ = depth_grid(seq)
    _, _, u, v = sampled_pixels()
    k = np.array([[525., 0., 320.], [0., 525., 240.], [0., 0., 1.]])
    frames = []
    for j, i in enumerate(indices):
        valid = np.isfinite(truth[j]) & (truth[j] > 0)
        frames.append(backproject(u[valid], v[valid], truth[j][valid], k, gt[i]))
    return centroids(frames)


def depth_metrics(seq, folder, poses, ref, gt, cloud):
    selected = np.isin(ref['raw_ids'], ref['commit_ids'])
    scale, rot, trans = sim3(poses[selected, :3, 3], gt[selected, :3, 3])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('关键帧尺度无效')
    ids, indices, truth, ordinary = depth_grid(seq)
    with np.load(folder / 'depth_samples.npz') as dense:
        np.testing.assert_array_equal(dense['ids'], ids)
        zs = dense['depth'].astype('float64') * scale
        ks = dense['intrinsics']
    if zs.shape != truth.shape or ks.shape != (len(ids), 3, 3):
        raise ValueError('深度或内参采样形状不匹配')
    good = np.isfinite(truth) & (truth > 0)
    valid = good & np.isfinite(zs) & (zs > 0)
    mask = valid & ordinary[:, None, None]
    expected = int(good[ordinary].sum())
    pixels = int(mask.sum())
    absrel = float(np.mean(np.abs(zs[mask] - truth[mask]) / truth[mask]) * 100) if pixels else None
    f1 = None
    if cloud and valid.any():
        aligned = poses.copy()
        aligned[:, :3, 3] = transform(poses[:, :3, 3], scale, rot, trans)
        aligned[:, :3, :3] = rot @ Rotation.from_matrix(poses[:, :3, :3]).as_matrix()
        x, y, _, _ = sampled_pixels()
        pred = [backproject(x[valid[j]], y[valid[j]], zs[j][valid[j]], ks[j], aligned[i])
                for j, i in enumerate(indices)]
        f1 = cloud_metrics(centroids(pred), reference_cloud(seq))['f1_05_percent']
    return absrel, f1, pixels, expected


def collect(seq, policy, cloud):
    folder = RAW / CLIPS[seq] / policy / seq
    values = [None] * len(COLUMNS)
    if not (folder / 'meta.json').exists():
        return values, None
    ref, _, raw, gt = clip_data(seq)
    meta = read(folder / 'meta.json')
    if meta['sequence'] != seq or meta['policy'] != policy or any(
            meta[k] != ref[k] for k in ('raw_ids', 'warmup_start', 'commit_ids')):
        raise ValueError('输入帧、预热或关键帧与原版不匹配')
    # Some older extension wrappers formed cycles owning GPU pools from an earlier
    # scene in the same process. Report only verified clean-stream allocation.
    memory = meta['peak_gib'] if meta.get('memory_protocol') == 'collect_before_stream_v1' else None
    values[4:] = [meta['fps'], meta['with_io_fps'], meta['fps'] / ref['fps'], memory]
    if not (folder / 'poses.npy').exists():
        return values, '位姿文件缺失'
    poses = np.load(folder / 'poses.npy').astype('float64')
    if poses.shape != (len(raw), 4, 4) or not np.isfinite(poses).all():
        raise ValueError('位姿形状或数值异常')
    pose = pose_score(poses, gt)[0]
    values[:2] = [pose['ate_m'], pose['rpe_rotation_deg']]
    if seq.startswith('7scenes/'):
        if not (folder / 'depth_samples.npz').exists():
            return values, '深度样本缺失'
        absrel, f1, count, expected = depth_metrics(seq, folder, poses, ref, gt, cloud)
        values[2:4] = [absrel, f1]
        if count != expected:
            return values, f'普通帧深度有效覆盖 {count}/{expected}'
    return values, None


def table(lines, header, rows):
    lines.extend(['', '| ' + ' | '.join(header) + ' |', '|' + '|'.join(['---'] * len(header)) + '|'])
    lines.extend('| ' + ' | '.join(row) + ' |' for row in rows)
    lines.append('')


def fields(values):
    return ['—' if v is None else f'{v:.{d}f}' for v, d in zip(values, DIGITS)]


def offline_section(lines):
    inputs = sorted(RAW.glob('region_policy_*_grid.mixed_320.json'))
    if not inputs:
        return
    lines.extend(['## 历史输出的逐块拼接诊断', '',
                  '对完整计算好的 320 宽普通帧预测，每帧将 48 块中的 5 块换成同帧原版深度。各项为同一批普通帧的 AbsRel 百分数，共用原版关键帧拟合的尺度。此项仅测选区潜力；运行时的稀疏网络、位姿与延迟由上表的真实推理评估。'])
    rows = []
    for path in inputs:
        info = read(path)
        b = info['budgets']['5']
        scores = []
        for key in ('low', 'full', 'random', 'rgb_detail', 'confidence', 'pre_moved_detail', 'oracle'):
            value = b.get(key)
            if isinstance(value, dict):
                value = value.get('absrel')
            scores.append('—' if value is None else f'{value:.3f}')
        rows.append([info['sequence'], str(info['frames']), *scores])
    table(lines, ['片段', '普通帧', '全低分', '全高分', '随机', 'RGB细节', '低置信', '历史细节平移', '真值选块'], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-cloud', action='store_true', help='Skip the 64-frame point-cloud comparison')
    args = parser.parse_args()
    status = {}
    for path in sorted(OUT.glob('*.status')):
        policy, suite = path.stem.rsplit('.', 1)
        if policy.startswith('post_sweep.'):
            continue
        status.setdefault(policy, []).append(f'{suite} {path.read_text().strip()}')
    policies = list(dict.fromkeys(BASELINES + list(status)))
    refreshed = datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')
    lines = ['# LingBot-Map v2 局部计算实验', '',
             f'更新于北京时间 {refreshed}。', '',
             '每段连续评测 256 帧，之前 64 帧用于建立历史。每个策略逐帧运行并输出位姿和深度。开发片段为 KITTI 09 和 office，复核片段为 KITTI 10、stairs 和 redkitchen。原版及统一分辨率的已测样本与本轮结果使用相同评测入口。',
             '', 'ATE 与相邻帧旋转 RPE 均为 RMSE，ATE 按整段位姿做 Sim(3) 对齐。室内深度只用各方法自身的关键帧中心与 GT 拟合 Sim(3)。普通帧 AbsRel 按有效 GT 像素汇总，点云 F1 在 64 个采样帧、36×64 网格上用同一关键帧变换计算，距离阈值 5 cm。',
             '', '推理 FPS 含模型及策略内部计算和同步，含读图 FPS 另计读图、解码、预处理与传入显卡。两者的输出均留在 GPU。倍速以同段原版的推理 FPS 为基准。显存只列清理过上一段缓存后的 PyTorch 峰值已分配 GiB。独立复测见 engineering_repeats.md。空格标为“—”。KITTI 只评位姿。']
    if args.no_cloud:
        lines.append('本次刷新跳过了点云计算。')
    records, notes = {}, []
    for seq in CLIPS:
        for policy in policies:
            try:
                values, issue = collect(seq, policy, not args.no_cloud)
            except (OSError, KeyError, ValueError, EOFError, AssertionError, BadZipFile) as error:
                values = [None] * len(COLUMNS)
                message = str(error).partition('\n')[0]
                issue = f'归档暂不可评分 · {type(error).__name__} · {message}'
            records[policy, seq] = values
            if issue:
                notes.append(f'{seq} / {policy}，{issue}')
    lines += ['', '## 等序列均值', '',
              'KITTI 与 7Scenes 分别按每段等权平均，包括各段峰值显存与相对原版倍速。每项需覆盖该组所有片段才显示均值。部分完成的结果见下方逐片段表。']
    rows = []
    for group in ('kitti', '7scenes'):
        scenes = [s for s in CLIPS if s.startswith(group + '/')]
        for policy in policies:
            series = [records[policy, s] for s in scenes]
            done = sum(r[0] is not None for r in series)
            means = [np.mean(col) if all(v is not None for v in col) else None for col in zip(*series)]
            rows.append([group, policy, f'{done}/{len(scenes)}', *fields(means)])
    table(lines, ['数据集', '方法', '已测位姿', *COLUMNS], rows)
    lines += ['## 逐片段真实推理']
    for seq in CLIPS:
        lines += ['', '### ' + seq]
        table(lines, ['方法', *COLUMNS], [[p, *fields(records[p, seq])] for p in policies])
    lines += ['## 任务记录', '']
    lines.extend(f'- {p} · {", ".join(s)}' for p, s in status.items())
    lines.extend('- ' + note for note in notes)
    lines.append('')
    offline_section(lines)
    target = OUT / 'report.md'
    with NamedTemporaryFile('w', dir=OUT, delete=False) as tmp:
        tmp.write('\n'.join(lines).rstrip() + '\n')
    Path(tmp.name).replace(target)
    print(target)


if __name__ == '__main__':
    main()
