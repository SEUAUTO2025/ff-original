"""Compare predicted and measured fused world points at a common grid and metric scale."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from geometry_points import OUT, ROOT, open_sequence, put, raster


def vox(points, voxel=0.02):
    """Reduce to one centroid per occupied world-space voxel."""
    points = np.asarray(points)
    if len(points) == 0:
        return points.reshape(0, 3)
    cells = np.floor(points / voxel).astype(np.int64)
    cells -= cells.min(axis=0)
    stride = cells.max(axis=0) + 1
    if np.prod(stride.astype(object)) >= 2**62:
        raise ValueError('World coordinates exceed voxel index capacity')
    address = (cells[:, 0] * stride[1] + cells[:, 1]) * stride[2] + cells[:, 2]
    _, point_cell = np.unique(address, return_inverse=True)
    point_count = np.bincount(point_cell)
    return np.stack([
        np.bincount(point_cell, weights=coordinate) / point_count for coordinate in points.T
    ], axis=-1)


def transform(points, camera_to_world):
    return points @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]


def cloud_metrics(predicted, reference):
    if len(predicted) and len(reference):
        precision = (cKDTree(reference).query(predicted, workers=2)[0] <= 0.05).mean()
        recall = (cKDTree(predicted).query(reference, workers=2)[0] <= 0.05).mean()
    else:
        precision = recall = 0.
    return dict(f1_pct=200 * precision * recall / max(precision + recall, 1e-12),
                precision_pct=100 * precision, recall_pct=100 * recall,
                pred=len(predicted), gt=len(reference))


def calc(prediction, native, gt, sequence):
    ids = prediction['ids'].ravel().astype(int)
    ix = np.searchsorted(gt['ids'], ids)
    np.testing.assert_array_equal(gt['ids'][ix], ids)
    assert len(ids) == 80 and np.all(np.diff(ids) == 1)
    warm_id = int(native['warm_id'].ravel()[-1])
    assert warm_id == int(prediction['warm_id'].ravel()[-1]) == ids[0] - 1
    warm_depth = raster(native['warm_z'])
    measured_depth = sequence.frame(warm_id).depth[4::8, 4::8]
    shared = (warm_depth > 0) & np.isfinite(warm_depth) & (measured_depth > 0)
    if not shared.any():
        raise ValueError('No common pre-evaluation depth samples to determine metric scale')
    scale = float(np.median(measured_depth[shared] / warm_depth[shared]))

    warm_gt = sequence.poses[warm_id]
    warm_pred = prediction['warm_pose'].reshape(4, 4).astype(float)
    rotation = warm_gt[:3, :3] @ np.linalg.inv(warm_pred[:3, :3])
    shift = warm_gt[:3, 3] - scale * (rotation @ warm_pred[:3, 3])
    np.testing.assert_allclose(rotation @ warm_pred[:3, :3], warm_gt[:3, :3], atol=1e-7)
    np.testing.assert_allclose(scale * rotation @ warm_pred[:3, 3] + shift, warm_gt[:3, 3], atol=1e-7)

    z = raster(prediction['z'] if 'z' in prediction else prediction['depth'])
    support = (z > 0) & np.isfinite(z)
    for name in ('support', 'conf', 'confidence'):
        if name in prediction:
            support &= raster(prediction[name]) > 0
            break
    depth = gt['depth'][ix]
    valid = depth > 0
    new = (gt['mask'][ix] == 2) & ~gt['key'][ix, None, None]
    assert np.all(valid[new])
    uv = np.stack([gt['x'], gt['y'], np.ones_like(gt['x'])], axis=-1)
    predicted, reference = [], []
    for j, k in enumerate(ix):
        # Both model exports use camera-to-world poses and K in the shared RGB canvas.
        pred_rays = uv @ np.linalg.inv(prediction['K'][j]).T
        pose = prediction['pose'][j].astype(float)
        pose[:3, :3] = rotation @ pose[:3, :3]
        pose[:3, 3] = scale * rotation @ pose[:3, 3] + shift
        predicted.append(transform(scale * z[j, ..., None] * pred_rays, pose))
        gt_rays = uv @ np.linalg.inv(gt['K'][k]).T
        reference.append(transform(depth[j, ..., None] * gt_rays, gt['c2w'][k]))
    predicted, reference = np.asarray(predicted), np.asarray(reference)
    result = dict(metric_scale=scale, warm_pose_source='method-specific C2W', n_frames=len(ids))
    regions = [('entire', support, valid), ('gt_observed_rays', support & valid, valid),
               ('novel', support & new, new)]
    for name, pred_mask, gt_mask in regions:
        result[name] = cloud_metrics(vox(predicted[pred_mask]), vox(reference[gt_mask]))
        result[name].update(pred_rays=int(pred_mask.sum()), gt_rays=int(gt_mask.sum()))
    return result


def main():
    rows, skipped = [], []
    for label_path in sorted(OUT.glob('*.npz')):
        with np.load(label_path) as labels:
            gt = dict(labels)
        scene, start = label_path.stem.rsplit('_', 1)
        seq = open_sequence('7scenes/' + scene)
        for model in ['ling', 'abot']:
            run_dir = ROOT / model / label_path.stem
            native_path = run_dir / 'full.npz'
            if not native_path.exists():
                continue
            with np.load(native_path) as native_file:
                native = {key: native_file[key] for key in ('warm_id', 'warm_z')}
            for path in sorted(run_dir.glob('*.npz')):
                if path.name == 'warm.npz' or path.stem.startswith('.'):
                    continue
                with np.load(path) as raw:
                    if 'ids' not in raw:
                        continue
                    exported_pose = 'warm_pose' in raw
                    dependencies = [path, native_path, label_path, Path(__file__)]
                    if not exported_pose:
                        warm_path = run_dir / 'warm.npz'
                        if not warm_path.exists():
                            skipped.append(str(path.relative_to(ROOT)))
                            continue
                        dependencies.append(warm_path)
                    cache = OUT / 'fused_cache' / f'{model}__{label_path.stem}__{path.stem}.json'
                    stamp = [item.stat().st_mtime_ns for item in dependencies]
                    stored = json.loads(cache.read_text()) if cache.exists() else {}
                    if stored.get('stamp') == stamp:
                        result = stored['data']
                    else:
                        pred = dict(raw)
                        if not exported_pose:
                            # Early LingBot exports omitted warm pose. Accept only identical warm depth.
                            with np.load(warm_path) as warm:
                                np.testing.assert_array_equal(warm['warm_z'], pred['warm_z'])
                                pred['warm_pose'] = warm['warm_pose']
                        result = calc(pred, native, gt, seq)
                        cache.parent.mkdir(exist_ok=True)
                        put(cache, json.dumps(dict(data=result, stamp=stamp)))
                rows.append(dict(model=model, scene=scene, start=int(start), method=path.stem, **result))
    if not rows:
        return
    put(OUT / 'fused.json', json.dumps(dict(rows=rows, skipped_no_warm_pose=skipped), indent=2))
    lines = [
        '# 多帧融合点云：整图与新显露子图', '',
        '每个片段融合全部 80 个评分帧。各方法用自己的位姿、内参与支持深度，使用完整模型预热最后一帧深度统一确定尺度，然后用各自预热最后一帧的预测→真值相机位姿对齐世界系。无 ICP 或逐段 Sim(3) 拟合。采用 36×64 抽样，统一 GT 世界系 2cm voxel 取质心，5cm 双向最近邻。新显露子图只融合普通帧在共同 GT 新表面标签内的点，真值点保留在召回分母；同一面允许在多帧中出现，统一体素化。整图所有支持的预测均评价，Kinect 无测量处也可能产生预测点。另列仅 GT 可测射线上的融合结果。', '',
        '| 模型 | 片段 | 方法 | 整图 P % | 整图 R % | 整图 F1 % | 整图仅 GT 有深度射线 F1 % | 新面 P % | 新面 R % | 新面 F1 % |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in rows:
        entire, novel = row['entire'], row['novel']
        values = [entire['precision_pct'], entire['recall_pct'], entire['f1_pct'],
                  row['gt_observed_rays']['f1_pct'], novel['precision_pct'], novel['recall_pct'], novel['f1_pct']]
        labels = [row['model'], row['scene'], row['method']]
        lines.append('| ' + ' | '.join(labels + [f'{val:.2f}' for val in values]) + ' |')
    put(OUT / 'fused.md', '\n'.join(lines) + '\n')
    print(len(rows), 'rows;', len(skipped), 'waiting warm pose')


if __name__ == '__main__':
    main()
