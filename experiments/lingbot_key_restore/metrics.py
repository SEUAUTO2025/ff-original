"""CPU-only, full-sequence KITTI evaluation for restoring keyframe stages.

Example (no inference):
  python metrics.py --baselines-only
  python metrics.py --hybrid-root /path/to/results --sequences 02 08

Every model is aligned to GT exactly once per complete sequence. All role,
local-window and distance-segment metrics reuse those aligned trajectories.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path('/root/autodl-tmp')
BASE = ROOT/'evaluation/lingbot2_vs_abot_20261130'
ARCHIVE = ROOT/'outputs/lingbot2_pruning_limit_resume/results'
sys.path.insert(0, str(BASE))
from score import pose_score

LENGTHS = (100, 400, 800)
METHODS = ('native', 'b14', 'old_b16', 'hybrid')
NAMES = {'native': '原版', 'b14': '原密集校准 B14',
         'old_b16': '原密集校准 B16', 'hybrid': '恢复关键帧计算的 B16'}
IDS = {'b14': 'b14_01-01_05-10_typed_rollout_dense_v1',
       'old_b16': 'b16_01-01_05-10_12-12_typed_rollout_dense_v1'}


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def folder_for(method, scene, hybrid_root):
    if method == 'native':
        return BASE/'results/kitti'/scene/'lingbot2'
    if method in IDS:
        return ARCHIVE/IDS[method]/scene
    return hybrid_root/scene


def normalize_rotations(poses):
    poses = np.array(poses, dtype=np.float64, copy=True)
    poses[:, :3, :3] = Rotation.from_matrix(poses[:, :3, :3]).as_matrix()
    return poses


def rms(values, mask):
    values = np.asarray(values)[mask]
    return float(np.sqrt(np.mean(values**2))) if len(values) else None


def mean(values):
    return float(np.mean(values)) if len(values) else None


def segments_for(gt, keys, stride):
    """Select once from GT/keyframe IDs, then share every pair across models."""
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(gt[:, :3, 3], axis=0), axis=1))]
    candidates = np.arange(0, len(gt), stride)
    ends = {length: np.searchsorted(distance, distance[candidates]+length, side='left') for length in LENGTHS}
    # Main comparison: same starts across models AND all three distances;
    # all three reached endpoints must be ordinary frames.
    ordinary_common = ~keys[candidates]
    for length in LENGTHS:
        in_range = ends[length] < len(gt)
        ordinary_common &= in_range & ~keys[np.minimum(ends[length], len(gt)-1)]
    common800 = ends[800] < len(gt)
    result = {name: {} for name in ('ordinary_common_starts', 'ordinary_per_length', 'all_starts_compatible')}
    for length in LENGTHS:
        valid = (ends[length] < len(gt)) & ~keys[candidates]
        valid &= ~keys[np.minimum(ends[length], len(gt)-1)]
        for name, selected in [('ordinary_common_starts', ordinary_common),
                               ('ordinary_per_length', valid),
                               ('all_starts_compatible', common800)]:
            starts, final = candidates[selected], ends[length][selected]
            actual = distance[final]-distance[starts]
            if len(actual) and np.min(actual) < length-1.e-8:
                raise AssertionError('A distance segment failed its GT length threshold')
            if name.startswith('ordinary') and (keys[starts].any() or keys[final].any()):
                raise AssertionError('Segment endpoint entered a committed keyframe')
            result[name][str(length)] = dict(starts=starts.tolist(), ends=final.tolist(), count=len(starts),
                                            mean_actual_m=mean(actual), min_actual_m=float(actual.min()) if len(actual) else None,
                                            max_actual_m=float(actual.max()) if len(actual) else None)
    return distance, result


def segment_error(aligned, gt, distance, selection, length):
    starts, ends = np.asarray(selection['starts'], dtype=int), np.asarray(selection['ends'], dtype=int)
    if not len(starts):
        return dict(segments=0, translation_pct=None, rotation_deg_per_100m=None,
                    nominal_translation_pct=None, nominal_rotation_deg_per_100m=None,
                    translation_m=None, rotation_deg=None)
    gt_motion = np.linalg.inv(gt[starts]) @ gt[ends]
    pred_motion = np.linalg.inv(aligned[starts]) @ aligned[ends]
    error = np.linalg.inv(gt_motion) @ pred_motion
    t = np.linalg.norm(error[:, :3, 3], axis=1)
    r = np.degrees(Rotation.from_matrix(error[:, :3, :3]).magnitude())
    actual = distance[ends]-distance[starts]
    return dict(segments=len(starts), translation_pct=float(np.mean(t/actual)*100),
                rotation_deg_per_100m=float(np.mean(r/actual)*100),
                nominal_translation_pct=float(np.mean(t/length)*100),
                nominal_rotation_deg_per_100m=float(np.mean(r/length)*100),
                translation_m=float(t.mean()), rotation_deg=float(r.mean()))


def load_method(method, scene, record, native_info, gt, keys, distance, selections, hybrid_root):
    folder = folder_for(method, scene, hybrid_root)
    info = read(folder/'inference.json')
    if (info['status'] != 'complete' or info.get('speed_only', False) or info['frames'] != len(gt)
            or info['frame_list_sha256'] != record['frame_list_sha256']):
        raise ValueError(f'{folder}: missing or inconsistent full-sequence predictions')
    for field in ('persistent_raw_ids', 'checkpoint_sha256', 'input_wh'):
        if info['native'].get(field) != native_info['native'].get(field):
            raise ValueError(f'{folder}: protocol differs at {field}')
    raw = np.load(folder/'poses_raw.npy')
    if raw.shape != (len(gt), 4, 4) or not np.isfinite(raw).all():
        raise ValueError(f'{folder}: malformed trajectory')
    # Exactly one fit: every metric below receives the same aligned array.
    official, aligned, (scale, rotation, translation), ae, rt, rr = pose_score(raw, gt)
    adjacent_roles = {'ordinary_to_ordinary': ~keys[:-1] & ~keys[1:],
                      'key_to_key': keys[:-1] & keys[1:],
                      'key_boundary': keys[:-1] ^ keys[1:]}
    roles = {name: dict(pairs=int(mask.sum()), rpe_translation_m=rms(rt, mask), rpe_rotation_deg=rms(rr, mask))
             for name, mask in adjacent_roles.items()}
    stats = dict(method=method, scene=scene, source=str(folder), frames=len(gt),
                 poses_sha256=hashlib.sha256((folder/'poses_raw.npy').read_bytes()).hexdigest(),
                 whole_sequence=official,
                 role_ate=dict(ordinary=dict(frames=int((~keys).sum()), ate_m=rms(ae, ~keys)),
                               keyframes=dict(frames=int(keys.sum()), ate_m=rms(ae, keys))),
                 adjacent_pairs=roles,
                 alignment=dict(scale=float(scale), rotation=rotation.tolist(), translation=translation.tolist()),
                 segments={name: {length: segment_error(aligned, gt, distance, selection, int(length))
                                   for length, selection in values.items()} for name, values in selections.items()})
    if scene == '08':
        first, last = 1820, 1940
        if last >= len(gt):
            raise ValueError('KITTI 08 local window is outside the complete trajectory')
        pair_indices = np.arange(first, last)
        local = dict(raw_first=first, raw_last_inclusive=last, frames=last-first+1,
                     adjacent_pairs=last-first,
                     ate_m=float(np.sqrt(np.mean(ae[first:last+1]**2))),
                     rpe_translation_m=float(np.sqrt(np.mean(rt[pair_indices]**2))),
                     rpe_rotation_deg=float(np.sqrt(np.mean(rr[pair_indices]**2))))
        local['by_pair_role'] = {
            name: dict(pairs=int(mask[pair_indices].sum()),
                       rpe_translation_m=rms(rt[pair_indices], mask[pair_indices]),
                       rpe_rotation_deg=rms(rr[pair_indices], mask[pair_indices]))
            for name, mask in adjacent_roles.items()
        }
        stats['local_08_1820_1940'] = local
    return stats, raw, aligned


def aggregate(per_sequence, methods, scenes):
    result = {}
    for method in methods:
        rows = [r for r in per_sequence if r['method'] == method]
        if {r['scene'] for r in rows} != set(scenes):
            raise ValueError('Macro aggregation requires the same complete sequence set for every method')
        data = dict(sequences=scenes, sequence_count=len(scenes), frames=sum(r['frames'] for r in rows),
                    whole_sequence={k: float(np.mean([r['whole_sequence'][k] for r in rows]))
                                    for k in ('ate_m','rpe_translation_m','rpe_rotation_deg')},
                    role_ate={role: dict(frames=sum(r['role_ate'][role]['frames'] for r in rows),
                                        ate_m=mean([r['role_ate'][role]['ate_m'] for r in rows
                                                    if r['role_ate'][role]['ate_m'] is not None]))
                              for role in ('ordinary','keyframes')}, segments={})
        for selection in ('ordinary_common_starts', 'ordinary_per_length', 'all_starts_compatible'):
            data['segments'][selection] = {}
            for length in map(str, LENGTHS):
                group = [r['segments'][selection][length] for r in rows]
                valid = [g for g in group if g['segments'] > 0]
                data['segments'][selection][length] = dict(
                    sequences=len(valid), segments=sum(g['segments'] for g in valid),
                    **{key: mean([g[key] for g in valid]) for key in (
                        'translation_pct', 'rotation_deg_per_100m', 'nominal_translation_pct',
                        'nominal_rotation_deg_per_100m', 'translation_m', 'rotation_deg')})
        result[method] = data
    return result


def format_number(value, digits=4):
    return '—' if value is None else f'{value:.{digits}f}'


def markdown(payload):
    methods = payload['methods']
    scenes = payload['scenes']
    macro = payload['macro']
    lines = ['# 恢复关键帧计算：完整 KITTI 轨迹诊断', '',
             f"本次比较完整序列 {'、'.join(scenes)}。各模型每条序列仅进行一次相同实现的 Sim(3) 对齐，随后所有指标复用该结果；没有逐段或局部窗口重新对齐。",
             '所有误差与真值比较。均值先在各序列内部计算，再对序列等权平均。本报告不包含速度结论。', '',
             '| 方法 | 整体 ATE（米） | 普通帧 ATE（米） | 关键帧 ATE（米） | 整体平移 RPE（米） | 整体旋转 RPE（度） |',
             '|---|---:|---:|---:|---:|---:|']
    for method in methods:
        m = macro[method]
        values = [m['whole_sequence']['ate_m'], m['role_ate']['ordinary']['ate_m'], m['role_ate']['keyframes']['ate_m'],
                  m['whole_sequence']['rpe_translation_m'], m['whole_sequence']['rpe_rotation_deg']]
        lines.append('| '+NAMES[method]+' | '+' | '.join(map(format_number, values))+' |')
    selections = payload['segment_selections']
    counts = '；'.join(f"{scene}：{selections[scene]['ordinary_common_starts']['100']['count']} 个" for scene in scenes)
    lines += ['', f"主要长距离比较每 {payload['start_stride']} 帧取一个候选起点，只保留后续可覆盖 800 米、且起点和三个距离终点均为普通帧的共同起点（{counts}）。三个距离及所有模型使用相同起点。",
              '终点是累计真值路程首次达到 100／400／800 米的帧。主表按实际到达路程归一化；每格依次为平移误差百分比／旋转误差（度每 100 米）。', '',
              '| 方法 | 100 米 | 400 米 | 800 米 |', '|---|---:|---:|---:|']
    for method in methods:
        cells = []
        for length in map(str, LENGTHS):
            m = macro[method]['segments']['ordinary_common_starts'][length]
            cells.append(f"{format_number(m['translation_pct'],3)}／{format_number(m['rotation_deg_per_100m'],3)}")
        lines.append('| '+NAMES[method]+' | '+' | '.join(cells)+' |')
    lines += ['', '逐距离补充统计允许三个距离使用各自全部有效普通帧端点，模型之间仍严格共享相同起终点：', '',
              '| 距离 | 共同段数 | 方法 | 平移误差 % | 旋转误差 °/100米 |', '|---:|---:|---|---:|---:|']
    for length in map(str, LENGTHS):
        for method in methods:
            m = macro[method]['segments']['ordinary_per_length'][length]
            lines.append(f"| {length} | {m['segments']} | {NAMES[method]} | {format_number(m['translation_pct'],3)} | {format_number(m['rotation_deg_per_100m'],3)} |")
    counts = '；'.join(f"{scene}：{selections[scene]['all_starts_compatible']['100']['count']} 个" for scene in scenes)
    lines += ['', f'以下重现此前未限制端点角色的对照：共同起点仍须覆盖 800 米，允许关键帧端点（{counts}）。为与此前数字一致，此表分母使用名义长度 100／400／800 米，不能与上表混作同一口径。', '',
              '| 方法 | 100 米 | 400 米 | 800 米 |', '|---|---:|---:|---:|']
    for method in methods:
        cells = []
        for length in map(str, LENGTHS):
            m = macro[method]['segments']['all_starts_compatible'][length]
            cells.append(f"{format_number(m['nominal_translation_pct'],3)}／{format_number(m['nominal_rotation_deg_per_100m'],3)}")
        lines.append('| '+NAMES[method]+' | '+' | '.join(cells)+' |')
    local = [r for r in payload['per_sequence'] if 'local_08_1820_1940' in r]
    if local:
        lines += ['', 'KITTI 08 原始帧 1820–1940（两端均包含，121 帧、120 个相邻帧对）的局部误差；仍使用整条 08 的对齐参数：', '',
                  '| 方法 | 全部相邻对平移 RPE（米） | 全部相邻对旋转 RPE（度） | 普通→普通平移 RPE（米） | 普通→普通旋转 RPE（度） |',
                  '|---|---:|---:|---:|---:|']
        for row in local:
            m = row['local_08_1820_1940']; o = m['by_pair_role']['ordinary_to_ordinary']
            vals = [m['rpe_translation_m'], m['rpe_rotation_deg'], o['rpe_translation_m'], o['rpe_rotation_deg']]
            lines.append('| '+NAMES[row['method']]+' | '+' | '.join(map(format_number,vals))+' |')
    if payload['raw_keyframe_diagnostics']:
        lines += ['', '关键帧原始位姿与归档 B14 的一致性（未做任何额外对齐）：', '',
                  '| 序列 | 关键帧总数 | 逐元素完全一致帧数 | 全部关键帧最大元素差 |', '|---|---:|---:|---:|']
        for scene, row in payload['raw_keyframe_diagnostics'].items():
            lines.append(f"| {scene} | {row['keyframes']} | {row['hybrid_keyframes_bitwise_equal_count_b14']} | {row['hybrid_keyframes_max_abs_vs_b14']:.9g} |")
        lines += ['', '普通帧相对旧方法的变化：位置和朝向差在每种方法各自的整条真值对齐后计算；ATE 差为新方法减旧方法，负值表示真值误差降低。', '',
                  '| 序列 | 对照 | 普通帧数 | 平均位置差（米） | 平均朝向差（度） | 普通帧 ATE 差（米） |',
                  '|---|---|---:|---:|---:|---:|']
        for scene, comparisons in payload['ordinary_frame_changes'].items():
            for reference, row in comparisons.items():
                lines.append(f"| {scene} | {NAMES[reference]} | {row['ordinary_frames']} | {row['gt_aligned_position_difference_m']['mean']:.4f} | {row['gt_aligned_rotation_difference_deg']['mean']:.4f} | {row['delta_gt_ordinary_ate_m']:+.4f} |")
    lines += ['', '边界：长距离段统计为误差范数的均值，ATE 和相邻 RPE 为均方根。重叠段不是独立样本；普通帧端点的筛选也会改变所覆盖的路况。归一化误差下降不等于绝对漂移下降。',
              '普通帧与关键帧 ATE 使用各自模型整条轨迹拟合的同一变换；即使原始关键帧预测一致，两种模型的全局拟合差异也可能导致关键帧 ATE 不同。',
              'JSON 保存实际起终帧、真实段长统计、各序列结果、整条对齐参数以及模型输出哈希，便于核验。', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hybrid-root', type=Path, default=ROOT/'outputs/lingbot_key_restore/results')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/lingbot_key_restore')
    parser.add_argument('--sequences', nargs='+', default=['02','08'])
    parser.add_argument('--start-stride', type=int, default=10)
    parser.add_argument('--baselines-only', action='store_true')
    args = parser.parse_args()
    if args.start_stride < 1:
        parser.error('--start-stride must be positive')
    scenes = [str(x).zfill(2) for x in args.sequences]
    if len(set(scenes)) != len(scenes):
        parser.error('Sequences must be unique')
    methods = METHODS[:-1] if args.baselines_only else METHODS
    records = {r['scene']: r for r in read(BASE/'manifest.json') if r['dataset']=='kitti'}
    if any(scene not in records for scene in scenes):
        parser.error('Unknown KITTI sequence')
    rows, selections, diagnostics, support, ordinary_changes = [], {}, {}, {}, {}
    for scene in scenes:
        native_folder = folder_for('native', scene, args.hybrid_root)
        native_info = read(native_folder/'inference.json')
        gt = normalize_rotations(np.load(native_folder/'poses_gt.npy'))
        keys = np.zeros(len(gt), dtype=bool)
        keys[native_info['native']['persistent_raw_ids']] = True
        distance, selection = segments_for(gt, keys, args.start_stride)
        selections[scene] = selection
        support[scene] = dict(frames=len(gt), path_m=float(distance[-1]), keyframes=int(keys.sum()),
                              ordinary_frames=int((~keys).sum()))
        raw_predictions, aligned_predictions, scene_rows = {}, {}, {}
        for method in methods:
            row, raw, aligned = load_method(method, scene, records[scene], native_info, gt, keys, distance, selection, args.hybrid_root)
            rows.append(row)
            raw_predictions[method] = raw
            aligned_predictions[method] = aligned
            scene_rows[method] = row
        if 'hybrid' in raw_predictions:
            a, b = raw_predictions['hybrid'], raw_predictions['b14']
            diagnostics[scene] = dict(
                keyframes=int(keys.sum()),
                hybrid_keyframes_bitwise_equal_b14=bool(np.array_equal(a[keys], b[keys])),
                hybrid_keyframes_bitwise_equal_count_b14=int(np.all(a[keys] == b[keys], axis=(1,2)).sum()),
                hybrid_keyframes_max_abs_vs_b14=float(np.max(np.abs(a[keys]-b[keys]))),
                note='Raw pose arrays before independent full-sequence Sim(3); a state/path consistency diagnostic')
            ordinary_changes[scene] = {}
            ordinary = ~keys
            for reference in ('b14', 'old_b16'):
                aa, bb = aligned_predictions['hybrid'][ordinary], aligned_predictions[reference][ordinary]
                pos = np.linalg.norm(aa[:,:3,3]-bb[:,:3,3], axis=1)
                rot = np.degrees(Rotation.from_matrix(np.transpose(aa[:,:3,:3],(0,2,1)) @ bb[:,:3,:3]).magnitude())
                def distribution(values):
                    return dict(mean=float(np.mean(values)), p95=float(np.quantile(values,.95)), maximum=float(np.max(values)))
                current_pairs = scene_rows['hybrid']['adjacent_pairs']['ordinary_to_ordinary']
                reference_pairs = scene_rows[reference]['adjacent_pairs']['ordinary_to_ordinary']
                ordinary_changes[scene][reference] = dict(
                    ordinary_frames=int(ordinary.sum()),
                    raw_max_abs_element=float(np.max(np.abs(a[ordinary]-raw_predictions[reference][ordinary]))),
                    raw_bitwise_equal_frames=int(np.all(a[ordinary] == raw_predictions[reference][ordinary],axis=(1,2)).sum()),
                    gt_aligned_position_difference_m=distribution(pos),
                    gt_aligned_rotation_difference_deg=distribution(rot),
                    delta_gt_ordinary_ate_m=scene_rows['hybrid']['role_ate']['ordinary']['ate_m']-scene_rows[reference]['role_ate']['ordinary']['ate_m'],
                    delta_gt_ordinary_pair_rpe_translation_m=(current_pairs['rpe_translation_m']-reference_pairs['rpe_translation_m']) if current_pairs['pairs'] else None,
                    delta_gt_ordinary_pair_rpe_rotation_deg=(current_pairs['rpe_rotation_deg']-reference_pairs['rpe_rotation_deg']) if current_pairs['pairs'] else None,
                    note='Output differences after each model whole-sequence GT Sim3; not teacher-accuracy claims. Raw element differences are coordinate-dependent diagnostics.')
    payload = dict(schema_version=1, scenes=scenes, methods=list(methods), start_stride=args.start_stride,
                   scope='CPU metrics on saved complete trajectories; no inference or speed measurement',
                   alignment='Official pose_score, one whole-sequence Sim(3) per method and sequence; reused everywhere',
                   aggregation='Within-sequence mean segment norms, then equal-weight sequence macro; ATE/adjacent RPE use RMS',
                   segment_threshold='First frame whose cumulative GT travelled path reaches starting distance plus requested metres',
                   ordinary_definition='Not present in the official full-sequence Uniform320 persistent_raw_ids',
                   support=support, segment_selections=selections, per_sequence=rows,
                   macro=aggregate(rows, methods, scenes), raw_keyframe_diagnostics=diagnostics,
                   ordinary_frame_changes=ordinary_changes)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'.metrics.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        suffix = '_baselines' if args.baselines_only else ''
        save(args.output/f'metrics{suffix}.json', payload)
        (args.output/f'report{suffix}.md').write_text(markdown(payload))
    print(json.dumps(dict(output=str(args.output), methods=list(methods), scenes=scenes,
                          macro=payload['macro']), indent=2))


if __name__ == '__main__':
    main()
