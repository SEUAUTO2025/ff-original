"""Join the frame-local and fused quality evaluations and audit the common evaluation mask."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from geometry_points import OUT, ROOT, put
from geometry_select import key


METHODS = ('full', 'matching', 'key4', 'quarter_border', 'quarter_guided',
           'quarter_border_memory', 'quarter_memory')
METRICS = ('local_new_f1', 'fused_new_precision', 'fused_new_recall', 'fused_new_f1',
           'fused_all_f1', 'gt_depth_fused_all_f1')
HEADER = '| 模型 | {scope} | 策略 | 同帧新面 F1 | 融合新面 P | 融合新面 R | 融合新面 F1 | 融合整图 F1 | GT 有效射线整图 F1 |'
RULE = '|---|---|---|---:|---:|---:|---:|---:|---:|'


def report_line(row, scope):
    values = [row['model'], scope, row['method']] + [f'{row[m]:.2f}' for m in METRICS]
    return '| ' + ' | '.join(values) + ' |'


def main():
    with (OUT / 'regional_points.json').open() as handle:
        point_rows = {r['path']: r for r in json.load(handle)}
    with (OUT / 'fused.json').open() as handle:
        fused_rows = {(r['model'], r['scene'], r['method']): r for r in json.load(handle)['rows']}
    reports, audits = [], []
    for label_path in sorted(OUT.glob('*.npz')):
        scene, start = label_path.stem.rsplit('_', 1)
        with np.load(label_path) as gt:
            ids = gt['ids']
            frame_in_clip = ids - int(start)
            planned = np.array([key(j) for j in frame_in_clip])
            native4 = (frame_in_clip - 7) % 4 == 0
            np.testing.assert_array_equal(gt['key'], planned)
            novel = (gt['mask'] == 2) & ~planned[:, None, None]
            assert planned.sum() == 10 and (~planned).sum() == 70 and native4.sum() == 20
            assert np.all(gt['depth'][novel] > 0)
        n_new = int(novel.sum())
        scene_checks = {}
        gt_voxels = set()
        for model in ('ling', 'abot'):
            for method in METHODS:
                path = Path(model) / label_path.stem / f'{method}.npz'
                with np.load(ROOT / path) as pred:
                    np.testing.assert_array_equal(pred['ids'], ids)
                    np.testing.assert_array_equal(pred['key'], planned)
                    if method == 'key4':
                        np.testing.assert_array_equal(pred['native_key'], native4)
                        scene_checks[model] = dict(native_key4_frames=int(native4.sum()),
                                                   extra_native_frames_scored_ordinary=int((native4 & ~planned).sum()))
                local = point_rows[str(path)]['new']
                fused = fused_rows[(model, scene, method)]
                assert local['n_gt'] == fused['novel']['gt_rays'] == n_new
                gt_voxels.add(fused['novel']['gt'])
                reports.append(dict(model=model, scene=scene, start=int(start), method=method,
                                    local_new_f1=local['f1_pct'], fused_new_precision=fused['novel']['precision_pct'],
                                    fused_new_recall=fused['novel']['recall_pct'], fused_new_f1=fused['novel']['f1_pct'],
                                    fused_all_f1=fused['entire']['f1_pct'],
                                    gt_depth_fused_all_f1=fused['gt_observed_rays']['f1_pct']))
        assert len(gt_voxels) == 1
        audits.append(dict(scene=scene, start=int(start), ordinary_frames=int((~planned).sum()),
                           key8_frames=int(planned.sum()), n_gt_new_rays=n_new,
                           n_gt_new_voxels=next(iter(gt_voxels)), models_key4=scene_checks,
                           novel_mask_sha256=hashlib.sha256(novel.tobytes()).hexdigest()))
    assert len(reports) == len(METHODS) * 2 * 3
    grouped = defaultdict(list)
    for row in reports:
        grouped[row['model'], row['method']].append(row)
    macro = []
    for model in ('ling', 'abot'):
        for method in METHODS:
            rows = grouped[model, method]
            assert len(rows) == 3
            macro.append(dict(model=model, method=method, **{m: float(np.mean([r[m] for r in rows])) for m in METRICS}))
    put(OUT / 'final_quality.json', json.dumps(dict(audit=audits, macro=macro, scene=reports), indent=2))
    lines = [
        '# 原版、加密关键帧与局部补算的点云对照', '',
        '每段预热 16 帧，连续评分 80 帧。所有模型和策略沿用原始 8 帧关键帧周期的评测标签。三个片段各有 70 个普通帧；每 4 帧更新的策略在其中 10 帧运行完整网络，这 10 帧仍计入新显露评分。新面标签依据该表面相对历史已排定的 8 帧周期关键帧的可见性。', '',
        '全部指标单位为 %，距离阈值为 5 cm。同帧指标在每个视图独立检索，融合指标使用各方法预估位姿，把所有预测合并到同一坐标系并用 2 cm 体素去重。整图计入传感器深度空洞处的预测；最右列只计入有真值深度的射线。', '',
        '## 三个片段等权平均', '', HEADER.format(scope='范围'), RULE,
        *[report_line(row, '三段平均') for row in macro],
        '', '## 逐片结果', '', HEADER.format(scope='片段'), RULE,
        *[report_line(row, row['scene']) for row in reports],
        '', '## 共用的新显露真值', '',
        '| 片段 | 普通帧 | 原 8 帧周期关键帧 | 普通帧新显露射线 | 新显露 2 cm 体素 |',
        '|---|---:|---:|---:|---:|',
        *[f"| {a['scene']} | {a['ordinary_frames']} | {a['key8_frames']} | {a['n_gt_new_rays']} | {a['n_gt_new_voxels']} |" for a in audits],
    ]
    put(OUT / 'final_quality.md', '\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
