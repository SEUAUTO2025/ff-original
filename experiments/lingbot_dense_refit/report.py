"""Compare full-KITTI refitted b16 to the original fixed b16 and native GT results."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path('/root/autodl-tmp')
BASE = ROOT/'evaluation/lingbot2_vs_abot_20261130'
ARCHIVE = ROOT/'outputs/lingbot2_pruning_limit_resume'
sys.path.insert(0, str(BASE))
from score import pose_score

METRICS = ('ate_m', 'rpe_translation_m', 'rpe_rotation_deg')
METHOD_NAMES = {
    'native': '原版',
    'old_b16': '同布局原密集校准',
    'refit_b16': '同布局本轮微调',
}
REFERENCE_IDS = {
    'old_b16': 'b16_01-01_05-10_12-12_typed_rollout_dense_v1',
}


def read(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def folder_for(output, method, scene):
    if method == 'native':
        return BASE/'results/kitti'/scene/'lingbot2'
    if method in REFERENCE_IDS:
        return ARCHIVE/'results'/REFERENCE_IDS[method]/scene
    return output/'results'/scene


def load_row(folder, method, record):
    info, metrics = read(folder/'inference.json'), read(folder/'metrics.json')
    if (info['status'] != 'complete' or metrics['status'] != 'complete' or info['speed_only']
            or info['frames'] != record['frames'] or metrics['frames'] != record['frames']
            or info['frame_list_sha256'] != record['frame_list_sha256']):
        raise ValueError(f'{folder}: invalid full-sequence coverage or metric identity')
    native_info = read(folder_for(folder, 'native', record['scene'])/'inference.json')['native']
    for field in ('persistent_raw_ids', 'checkpoint_sha256', 'input_wh', 'precision'):
        if info['native'].get(field) != native_info.get(field):
            raise ValueError(f'{folder}: incompatible {field}')
    times = np.load(folder/'forward_seconds.npy')
    if len(times) != record['frames'] or not np.isfinite(times).all() or not (times > 0).all():
        raise ValueError(f'{folder}: invalid per-frame forward timing')
    execution_path = folder/'execution.json'
    execution = read(execution_path) if execution_path.exists() else {}
    concurrent = execution.get('concurrent_quality', False)
    # Native legacy protocol explicitly states single-worker isolation; new
    # results require an execution marker rather than assuming isolation.
    isolated = not concurrent and (method != 'refit_b16' or execution.get('isolation_verified', False))
    efficiency = read(folder/'efficiency.json')
    row = dict(method=method, scene=record['scene'], frames=record['frames'], **metrics['pose'],
               isolated_timing=isolated, gpu=efficiency.get('gpu'),
               full_forward_fps=float(len(times)/times.sum()) if isolated else None,
               steady_first512_fps=efficiency['fps'] if isolated else None,
               peak_allocated_gib=efficiency['peak_allocated_gib'], source=str(folder))
    if method != 'native':
        pred = np.load(folder/'poses_raw.npy')
        teacher = np.load(BASE/'results/kitti'/record['scene']/'lingbot2/poses_raw.npy')
        agreement, _, _, _, _, _ = pose_score(pred, teacher)
        row.update({f'teacher_{k}_in_native_scale' if k.endswith('_m') else f'teacher_{k}': value
                    for k, value in agreement.items()})
    return row


def aggregate(rows):
    result = dict(sequences=[r['scene'] for r in rows], sequence_count=len(rows), frames=sum(r['frames'] for r in rows))
    for key in METRICS:
        result[key] = float(np.mean([r[key] for r in rows]))
    timing = next((r for r in rows if r['scene'] == '10' and r['isolated_timing']), None)
    result['kitti10_isolated_full_forward_fps'] = timing['full_forward_fps'] if timing else None
    result['kitti10_isolated_steady_first512_fps'] = timing['steady_first512_fps'] if timing else None
    result['kitti10_gpu'] = timing['gpu'] if timing else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--sequences', nargs='+', default=['04', '07'])
    group.add_argument('--all', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    # All writers use one lock and atomic files. This handle intentionally lives
    # until process exit so two finished GPU shards cannot interleave tables.
    report_lock = (args.output/'.report.lock').open('a')
    fcntl.flock(report_lock, fcntl.LOCK_EX)
    records = {r['scene']: r for r in read(BASE/'manifest.json') if r['dataset'] == 'kitti'}
    selected = sorted(records) if args.all else [str(s).zfill(2) for s in args.sequences]
    if any(s not in records for s in selected):
        raise ValueError('Unknown KITTI sequence')
    rows, missing = [], []
    for method in ('native', 'old_b16', 'refit_b16'):
        for scene in selected:
            folder = folder_for(args.output, method, scene)
            if not (folder/'metrics.json').exists() or not (folder/'inference.json').exists():
                missing.append(dict(method=method, scene=scene))
                continue
            rows.append(load_row(folder, method, records[scene]))
    groups = {method: [r for r in rows if r['method'] == method] for method in {r['method'] for r in rows}}
    summaries = {method: aggregate(group) for method, group in groups.items()}
    refit_scenes = {r['scene'] for r in groups.get('refit_b16', [])}
    shared_scenes = set(refit_scenes)
    for method in ('native', 'old_b16'):
        shared_scenes &= {r['scene'] for r in groups.get(method, [])}
    paired = {method: aggregate([r for r in group if r['scene'] in shared_scenes])
              for method, group in groups.items() if shared_scenes}
    comparisons = {}
    if 'refit_b16' in paired:
        for baseline in ('native', 'old_b16'):
            if baseline not in paired or paired[baseline]['sequences'] != paired['refit_b16']['sequences']:
                continue
            comparisons[baseline] = {
                key: dict(delta=paired['refit_b16'][key]-paired[baseline][key],
                          ratio=paired['refit_b16'][key]/paired[baseline][key] if paired[baseline][key] else None)
                for key in METRICS
            }
            a, b = paired['refit_b16'], paired[baseline]
            if a['kitti10_isolated_full_forward_fps'] and b['kitti10_isolated_full_forward_fps'] and a['kitti10_gpu'] == b['kitti10_gpu']:
                comparisons[baseline]['kitti10_isolated_full_forward_speedup'] = a['kitti10_isolated_full_forward_fps']/b['kitti10_isolated_full_forward_fps']
    full = refit_scenes == set(records)
    native_full_ate = float(np.mean([
        read(BASE/'results/kitti'/scene/'lingbot2/metrics.json')['pose']['ate_m']
        for scene in sorted(records)
    ]))
    full_ate_threshold = native_full_ate * 1.10
    paired_ate_threshold = paired['native']['ate_m'] * 1.10 if paired else None
    payload = dict(
        scope='Complete KITTI sequences only; pose GT, no KITTI depth accuracy measured',
        quality_protocol='One full-sequence Sim(3), macro over sequences; adjacent-frame RPE',
        teacher_agreement='Secondary trajectory agreement after independent Sim(3) to native outputs; translation unit is native model scale, NOT metres',
        speed_protocol='Only isolated KITTI 10 whole-sequence N/sum(forward_seconds) is used for historical pruning speed comparisons. First64-excluded first512 efficiency is separate. IO/transfers/loading/compile excluded.',
        test_selection_notice='KITTI previously used to compare pruning layouts; these results are not pristine unseen-dataset generalization. Do not choose refit checkpoint from this table.',
        selected_sequences=selected, missing=missing, summaries=summaries, matched_completed_sequences=paired,
        refit_vs_baselines=comparisons, full_11_sequence_result=full,
        ate_thresholds_m=dict(full_11_sequences=full_ate_threshold, matched_completed_sequences=paired_ate_threshold),
        inherited_ate_only_acceptance=(paired['refit_b16']['ate_m']/paired['native']['ate_m'] <= 1.10) if full else None,
        acceptance_notice='Historical acceptance uses only macro ATE <=1.10x native; RPE remains a separate quality metric, not implicitly passed.',
    )
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output/'comparison.json', payload)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (args.output/'per_sequence.csv.tmp').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (args.output/'per_sequence.csv.tmp').replace(args.output/'per_sequence.csv')
    completed_frames = sum(records[scene]['frames'] for scene in refit_scenes)
    lines = ['# 固定删 16 层补偿微调：KITTI 全长序列评测', '',
             f'本轮微调已完成 **{len(refit_scenes)}/11 条全长序列，共 {completed_frames:,} 帧**。'
             + (f'已完成序列：{ "、".join(sorted(refit_scenes)) }。' if refit_scenes else ''),
             '三种方法均使用 512×288 输入、8 帧初始化、64 帧历史窗口，以及按完整序列确定的 Uniform320 关键帧；每帧运行完整预测头。',
             'ATE 和 RPE 均与真值轨迹比较；这里没有评测 KITTI 深度精度。', '']
    if paired:
        sequence_names = '、'.join(sorted(shared_scenes))
        paired_frames = paired['refit_b16']['frames']
        lines += [f'下表只比较三种方法均已完成的 **{len(shared_scenes)} 条相同序列（{sequence_names}，共 {paired_frames:,} 帧）**。各序列等权平均，误差越小越好。', '',
                  '| 方法 | 相同序列数 | ATE（米） | 平移 RPE（米） | 旋转 RPE（度） |',
                  '|---|---:|---:|---:|---:|']
        for method in ('native', 'old_b16', 'refit_b16'):
            row = paired[method]
            lines.append(f"| {METHOD_NAMES[method]} | {row['sequence_count']} | {row['ate_m']:.4f} | {row['rpe_translation_m']:.4f} | {row['rpe_rotation_deg']:.4f} |")
        current_ate = paired['refit_b16']['ate_m']
        distance = current_ate - paired_ate_threshold
        threshold_result = (f'低于参照线 {abs(distance):.4f} 米' if distance <= 0
                            else f'仍高于参照线 {distance:.4f} 米')
        lines += ['', f'在这 {len(shared_scenes)} 条相同序列上，原版 ATE 的 1.10 倍为 **{paired_ate_threshold:.4f} 米**；'
                  f'本轮微调为 **{current_ate:.4f} 米**，{threshold_result}。'
                  + ('' if full else '这只是当前已完成序列的对照，不能据此判断全部 11 条是否达标。')]
    else:
        lines += ['尚无三种方法均已完成的相同序列，暂不列均值比较表。']
    lines += ['', f'完整 11 条序列的正式 ATE 标准为 **不超过 {full_ate_threshold:.4f} 米**，'
              f'即完整原版均值 {native_full_ate:.4f} 米的 1.10 倍。'
              + (f'本轮完整结果为 {paired["refit_b16"]["ate_m"]:.4f} 米，'
                 f'{"达到" if paired["refit_b16"]["ate_m"] <= full_ate_threshold else "尚未达到"}该标准。'
                 if full else f'目前完成 {len(refit_scenes)}/11 条，暂不作完整评测达标判断。'),
              '该标准只约束 ATE；平移和旋转 RPE 仍须分别检查。']
    if paired:
        lines += ['', '已完成相同序列的逐条结果：', '',
                  '| 序列 | 方法 | 帧数 | ATE（米） | 平移 RPE（米） | 旋转 RPE（度） |',
                  '|---|---|---:|---:|---:|---:|']
        for scene in sorted(shared_scenes):
            for method in ('native', 'old_b16', 'refit_b16'):
                row = next(r for r in groups[method] if r['scene'] == scene)
                lines.append(f"| {scene} | {METHOD_NAMES[method]} | {row['frames']} | {row['ate_m']:.4f} | {row['rpe_translation_m']:.4f} | {row['rpe_rotation_deg']:.4f} |")
    if paired and paired['refit_b16']['kitti10_isolated_full_forward_fps']:
        lines += ['', 'KITTI 10 已有独占 GPU 的速度结果。以下为完整序列帧数除以同步前向推理总时长；只有相同 GPU 的结果可以计算加速比。', '',
                  '| 方法 | KITTI 10 推理速度（帧/秒） | GPU |', '|---|---:|---|']
        for method in ('native', 'old_b16', 'refit_b16'):
            row = paired[method]
            fps = row['kitti10_isolated_full_forward_fps']
            if fps:
                lines.append(f"| {METHOD_NAMES[method]} | {fps:.2f} | {row['kitti10_gpu']} |")
    else:
        lines += ['', '本轮尚无通过独占 GPU 检查的 KITTI 10 速度结果，因此不报告本轮加速比。']
    lines += ['', '速度统计不包含读图、预处理、主机与 GPU 之间的传输、导出、模型加载或首次编译。去掉前 64 帧的速度另存于 JSON，不能与上述全序列速度混用。',
              '本数据此前参与过删层布局比较，不能称为从未使用过的泛化集。本轮固定训练权重后再评测，不根据此表挑选权重。',
              '全部历史结果与逐序列原始数值保留在 comparison.json 和 per_sequence.csv 中。', '']
    (args.output/'report.md').write_text('\n'.join(lines))
    print(json.dumps(dict(completed={m:r['sequence_count'] for m,r in summaries.items()}, comparisons=comparisons), indent=2))


if __name__ == '__main__':
    main()
