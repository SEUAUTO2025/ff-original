"""Score completed pruning-guided runs and compare placements with paired native keyframes."""
import csv
import fcntl
import io
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/lingbot_pruning_guided'
sys.path.insert(0, str(ROOT / 'experiments/lingbot_spatial_recompute'))
import score_runs

GROUP_SIZES = {'dev': 3, 'confirm': 5}
SCORE_VERSION = '1'
SOURCES = ('meta.json', 'poses.npy', 'timing.npz', 'depth_samples.npz')
FIELDS = ('group', 'policy', 'scene', 'frames', 'start', 'commit_frames', 'fps', 'io_fps',
          'ate_m', 'rpe_translation_m', 'rpe_rotation_deg', 'f1_5cm_pct', 'peak_gib',
          'keyframe_check', 'pooled_fps', 'ate_ratio_gmean_current', 'source_signature')


def write_atomic(path, data):
    with NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as target:
        target.write(data)
        tmp = Path(target.name)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def signature(path):
    parts = [SCORE_VERSION]
    for name in SOURCES:
        f = path / name
        if f.exists():
            stat = f.stat()
            parts.append(f'{stat.st_size}-{stat.st_mtime_ns}')
        else:
            parts.append('-')
    return ':'.join(parts)


def check_keyframes(path, meta, native):
    if native is None:
        return 'pending'
    ref, ref_poses = native
    for field in ('raw_ids', 'commit_ids', 'sequence', 'warmup_start', 'frames'):
        if meta[field] != ref[field]:
            raise ValueError(f'Unpaired {field} at {path}')
    keys = np.isin(meta['raw_ids'], meta['commit_ids'])
    if not keys.any():
        raise ValueError(f'No scored committed frames at {path}')
    poses = np.load(path / 'poses.npy', mmap_mode='r')
    a, b = poses[keys], ref_poses[keys]
    if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
        raise ValueError(f'Committed poses differ from native at {path}')
    return 'exact'


def collect(out):
    cache = {}
    csv_path = out / 'metrics.csv'
    if csv_path.exists():
        with csv_path.open() as f:
            cache = {(r['group'], r['policy'], r['scene']): r for r in csv.DictReader(f)}
    ready = {}
    for meta in sorted((out/'runs').glob('*/*/*/*/meta.json')):
        group, policy, ds, seq, _ = meta.relative_to(out/'runs').parts
        if group not in GROUP_SIZES:
            continue
        try:
            content = json.loads(meta.read_text())
        except json.JSONDecodeError:
            # The benchmark emits its completion marker as a final plain write.
            if time.time() - meta.stat().st_mtime < 5:
                continue
            raise
        scene = f'{ds}/{seq}'
        if content['sequence'] != scene:
            raise ValueError(f'Mismatched scene at {meta}')
        ready[group, policy, scene] = (meta.parent, content)
    native = {(g, s): (m, np.load(p/'poses.npy', mmap_mode='r')) for (g, k, s), (p, m)
              in ready.items() if k == 'native'}

    rows = []
    old_out, old_official, atom = score_runs.OUT, score_runs.OFFICIAL, score_runs.atom
    score_runs.OUT = out
    score_runs.OFFICIAL = out / 'inputs'
    # Underlying memoized depth/poses depend on the active manifest root.
    score_runs.targets.cache_clear()
    score_runs.truth_cloud.cache_clear()
    # Keep the single CSV as the durable score cache. This also avoids writing
    # into links to baselines created by the preceding study.
    score_runs.atom = lambda *_: None
    try:
        for key, (path, meta) in ready.items():
            group, policy, scene = key
            sig = signature(path)
            check = check_keyframes(path, meta, native.get((group, scene)))
            prev = cache.get(key)
            if prev is not None and prev.get('source_signature') == sig:
                row = dict(prev)
            else:
                row = score_runs.score(path)
            row.update(group=group, policy=policy, scene=scene, keyframe_check=check,
                       source_signature=sig, pooled_fps='', ate_ratio_gmean_current='')
            rows.append(row)
    finally:
        score_runs.OUT, score_runs.OFFICIAL, score_runs.atom = old_out, old_official, atom
        score_runs.targets.cache_clear()
        score_runs.truth_cloud.cache_clear()
    return rows


def summaries(rows):
    variants = {}
    for r in rows:
        variants.setdefault((r['group'], r['policy']), {})[r['scene']] = r
    result = []
    for (group, policy), scene_rows in sorted(variants.items()):
        current = variants.get((group, 'current'), {})
        native = variants.get((group, 'native'), {})
        if (len(scene_rows) != GROUP_SIZES[group] or scene_rows.keys() != native.keys()
                or any(r['keyframe_check'] != 'exact' for r in scene_rows.values())):
            continue
        n = sum(int(r['frames']) for r in scene_rows.values())
        fps = n / sum(int(r['frames']) / float(r['fps']) for r in scene_rows.values())
        ratio = ''
        if scene_rows.keys() == current.keys():
            pairs = [(float(r['ate_m']), float(current[s]['ate_m'])) for s, r in scene_rows.items()]
            if all(b > 0 for _, b in pairs):
                ratio = (0.0 if any(a == 0 for a, _ in pairs) else
                         math.exp(sum(math.log(a/b) for a, b in pairs)/len(pairs)))
        for r in scene_rows.values():
            r.update(pooled_fps=fps, ate_ratio_gmean_current=ratio)
        result.append((group, policy, len(scene_rows), fps, ratio))
    return result


def render(out, rows):
    sums = summaries(rows)
    protocol = out/'protocol.json'
    spec = json.loads(protocol.read_text()) if protocol.is_file() else {}
    plan = spec.get('zero_based_group_cuts', {})
    buf = io.StringIO()
    extra = sorted({k for r in rows for k in r if k not in FIELDS})
    writer = csv.DictWriter(buf, fieldnames=[*FIELDS, *extra])
    writer.writeheader()
    writer.writerows(rows)
    lines = ['# LingBot 原生 512×288 跳算位置比较', '']
    if plan:
        lines += ['## 跳算位置', '',
                  '编号从聚合主干的第 1 个 block 开始。每两个 block 构成一组。下列每个区间单独校正，关键帧运行全部 48 个 block。', '',
                  '| 方案 | 普通帧跳过的 block | 跳算 block 数 | 校正段数 |',
                  '|---|---|---:|---:|']
        for name, cuts in plan.items():
            blocks = '，'.join(f'{2*a+1}–{2*b+2}' for a, b in cuts) or '—'
            count = sum(2*(b-a+1) for a, b in cuts)
            lines.append(f'| {name} | {blocks} | {count} | {len(cuts)} |')
        lines += ['', '## 配置汇总', '']
        for grp, scenes in spec.get('groups', {}).items():
            n = spec['frames'][grp]
            windows = '，'.join(f'{scene} {start}–{start+n-1}' for scene, start in scenes)
            title = {'dev':'开发', 'confirm':'独立确认'}[grp]
            lines.extend([f'{title}片段每段 {n} 帧，原始帧号含两端。{windows}。', ''])
    lines += ['所有配置逐帧输出位姿和深度。汇总只纳入与原版共享相同片段、且关键帧位姿逐字节一致的完整配置。'
             'FPS 按总帧数除以总推理时间计算。ATE 比为各片段 ATE 除以同片段现有连续方案（current）后取几何均值，小于 1 表示改善。',
             '', '| 组别 | 方案 | 完成片段 | 推理 FPS ↑ | 相对 current 的 ATE 比 ↓ |',
             '|---|---|---:|---:|---:|']
    fmt = lambda v: f'{float(v):.4f}' if v != '' else '—'
    for group, policy, count, fps, ratio in sums:
        lines.append(f'| {group} | {policy} | {count} | {fps:.2f} | {fmt(ratio)} |')
    if not sums:
        lines.append('| — | 等待首个完整配置 | — | — | — |')
    lines += ['', '## 逐片段结果', '',
              '| 组别 | 方案 | 片段 | 帧数 | FPS ↑ | ATE m ↓ | 平移 RPE m ↓ | 旋转 RPE ° ↓ | 室内 F1@5cm % ↑ | 关键帧 |',
              '|---|---|---|---:|---:|---:|---:|---:|---:|---|']
    for r in rows:
        values = [fmt(r[k]) for k in ('ate_m', 'rpe_translation_m', 'rpe_rotation_deg')]
        f1 = float(r['f1_5cm_pct']) if r.get('f1_5cm_pct', '') != '' else None
        check = '一致' if r['keyframe_check'] == 'exact' else '等待原版'
        lines.append(f"| {r['group']} | {r['policy']} | {r['scene']} | {r['frames']} | {float(r['fps']):.2f} | "
                     + ' | '.join(values) + ' | ' + (f'{f1:.2f}' if f1 is not None else '—') + f' | {check} |')
    write_atomic(out / 'metrics.csv', buf.getvalue())
    write_atomic(out / 'report.md', '\n'.join(lines)+'\n')


def refresh(out=OUT):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # On the local Linux filesystem the directory itself is a stable lock inode.
    fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        rows = collect(out)
        render(out, rows)
        return rows
    finally:
        os.close(fd)


if __name__ == '__main__':
    print(f'{len(refresh())} scored', flush=True)
