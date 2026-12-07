import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/lingbot_speed_budget/cache_comparison'
sys.path.insert(0, str(ROOT/'experiments/lingbot_spatial_recompute'))
import score_runs
sys.path.insert(0, str(ROOT/'baseline/lingbot-map-v2/lingbot_map2/utils'))
from load_fn import uniform_keyframe_ids


def main():
    score_runs.OUT = OUT
    score_runs.OFFICIAL = ROOT/'outputs/lingbot_pruning_guided/inputs'
    metrics = []
    for p in sorted((OUT/'runs').glob('*/*/*/*/meta.json')):
        path = p.parent
        group, policy, ds, seq, _ = p.relative_to(OUT/'runs').parts
        baseline = OUT/'runs'/group/'native'/ds/seq
        if not (baseline/'meta.json').is_file():
            continue
        meta = json.loads(p.read_text())
        ref = json.loads((baseline/'meta.json').read_text())
        for field in ('commit_ids', 'raw_ids', 'warmup_start'):
            assert ref[field] == meta[field], (p, field)
        keys = np.isin(meta['raw_ids'], meta['commit_ids'])
        poses = np.load(path/'poses.npy')
        ref_poses = np.load(baseline/'poses.npy')
        assert poses[keys].tobytes() == ref_poses[keys].tobytes(), p
        row = score_runs.score(path)
        row['native_key_poses_identical'] = True
        # The first 8 arrivals initialize the model. All later writes follow
        # the original Uniform320 list over the whole source sequence.
        mroot = score_runs.OFFICIAL if '_seq-' in seq else score_runs.BASE
        manifest = json.loads((mroot/'data'/ds/seq/'manifest.json').read_text())
        n = manifest['frames']
        # Derive pre-evaluation commits from the native Uniform320 schedule.
        all_keys = set(uniform_keyframe_ids(n, prefix=8))
        warm = meta['warmup_start']
        persistent = set(range(warm, warm+8)) | {i for i in all_keys if i >= warm}
        committed = sum(i < meta['raw_ids'][0] for i in persistent)
        eligible = 0
        for i in meta['raw_ids']:
            if i not in persistent and committed >= 24:
                eligible += 1
            committed += i in persistent
        row['ordinary_eligible_at_recent16'] = eligible
        stats = meta['tracking_stats'].get('ordinary_cache')
        if stats is not None:
            before = 0
            active_before = 0
            for i in range(warm, meta['raw_ids'][0]):
                if i not in persistent and before >= 24:
                    active_before += 1
                before += i in persistent
            assert active_before + eligible == stats['compressed_frames'], (p, eligible, stats)
        metrics.append(row)
    if not metrics:
        return
    fields = list(dict.fromkeys(k for r in metrics for k in r))
    with (OUT/'metrics.csv').open('w') as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(metrics)
    groups = defaultdict(dict)
    for r in metrics:
        groups[r['group'],r['policy']][r['scene']] = r
    lines = ['# 原生 512×288 普通帧历史 K/V 对照', '',
             '所有方案逐帧运行原位姿头和稠密深度头。clips 预热 64 帧，每段测 256 帧。long_prefix 在相同测试帧之前延长预热，KITTI 07 为 320 帧，VBR 为 512 帧。全程沿用原关键帧提交策略，逐片段检查关键帧位姿逐字节一致。FPS 按总帧数除以总推理时间计算。含读图 FPS 另计。室内 F1@5cm 为该片段的抽样点云指标。', '',
             '| 组别 | 方案 | 片段数 | 模型 FPS ↑ | 含读图 FPS ↑ | 相对原版 |',
             '|---|---|---:|---:|---:|---:|']
    for (g, name), scenes in sorted(groups.items()):
        if set(scenes) != set(groups[g,'native']):
            continue
        n = sum(r['frames'] for r in scenes.values())
        def pooled(records, k):
            return n / sum(r['frames']/r[k] for r in records)
        fps = pooled(scenes.values(), 'fps')
        io = pooled(scenes.values(), 'io_fps')
        speedup = fps/pooled(groups[g,'native'].values(), 'fps')
        lines.append(f'| {g} | {name} | {len(scenes)} | {fps:.2f} | {io:.2f} | {speedup:.3f}× |')
    lines += ['', '| 组别 | 方案 | 片段 | 模型 FPS ↑ | ATE m ↓ | 相邻旋转 RPE ° ↓ | 室内 F1@5cm % ↑ | 符合压缩条件的普通帧 / 256 帧 |',
              '|---|---|---|---:|---:|---:|---:|---:|']
    for r in metrics:
        f1 = f"{r['f1_5cm_pct']:.2f}" if 'f1_5cm_pct' in r else '—'
        lines.append(f"| {r['group']} | {r['policy']} | {r['scene']} | {r['fps']:.2f} | {r['ate_m']:.4f} | {r['rpe_rotation_deg']:.3f} | {f1} | {r['ordinary_eligible_at_recent16']} |")
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
