"""Office clip ground-truth depth and point clouds on the same sample grid as the pilot."""
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / 'evaluation/lingbot2_vs_abot_20261130'
sys.path.insert(0, str(EVAL))
from score import registered_depth, voxel, cloud_metrics, icp, sim3, transform


def run(out):
    stem = out / '7scenes-office_511.json'
    records = json.loads(stem.read_text())
    reps = {row['policy']: row['rep'] for row in reversed(records['runs'])}
    manifest = json.loads((EVAL / 'data/7scenes/office/manifest.json').read_text())
    scale = json.loads((EVAL / 'results/7scenes/office/lingbot2/pose_alignment.json').read_text())['scale']
    pose_gt = np.load(manifest['gt'])
    xyz = {k: [] for k in reps}
    absrel = {k: [] for k in reps}
    clouds_gt, frames = [], []
    with np.load(stem.with_suffix('.traces.npz')) as data:
        u, v = np.meshgrid(data['depth_uv_model_x'], data['depth_uv_model_y'])
        x = np.rint((u + .5)/.8 - .5).astype(int)
        y = np.rint((v + 48 + .5)/.8 - .5).astype(int)
        # Materialize each array once, outside the per-frame loop over a compressed NPZ.
        samples = {k: [data[f'{rep}_{name}'] for name in ('intrinsics','poses','depth')] for k,rep in reps.items()}
        for j, i in enumerate(data['ids']):
            if i % 5:
                continue
            p = Path(manifest['images'][i])
            gt = registered_depth(p.with_name(p.name.replace('.color.png', '.depth.png')))[y,x]
            ok = gt > 0
            z = gt[ok]
            if not len(z):
                continue
            frames.append(int(i))
            g = np.stack([(x[ok]-320)*z/525, (y[ok]-240)*z/525, z], axis=-1)
            clouds_gt.append(g @ pose_gt[i,:3,:3].T + pose_gt[i,:3,3])
            for policy, (Ks, Ts, Ds) in samples.items():
                K, T = Ks[j], Ts[j]
                d = Ds[j][ok].astype(float)
                assert np.all(np.isfinite(d) & (d > 0))
                vcam = np.stack([(u[ok]-K[0,2])*d/K[0,0], (v[ok]-K[1,2])*d/K[1,1], d], axis=-1)
                xyz[policy].append(vcam @ T[:3,:3].T + T[:3,3])
                absrel[policy].append(np.mean(abs(scale*d-z)/z))
    gt = np.concatenate(clouds_gt)
    colors = np.zeros_like(gt)
    gv, _ = voxel(gt, colors)
    res = dict(scene='7scenes/office', frame_ids=frames, valid_rgbd_pixels=len(gt), shared_depth_scale=scale,
               protocol='Every fifth raw frame in absolute frames 511-606. Same 8-pixel model-space sampling grid, valid registered GT, native whole-sequence scale for all depth outputs. Cloud evaluated with each predicted map independently aligned using geometry Sim(3) then ICP on common registered ground truth. Clip diagnostics only.')
    for policy in reps:
        pts = np.concatenate(xyz[policy])
        aligned = transform(pts, *sim3(pts, gt))
        pv, _ = voxel(aligned, colors)
        fitted, _, _ = icp(pv, gv)
        res[policy] = dict(depth_gt_absrel_pct=float(np.mean(absrel[policy]))*100, **cloud_metrics(fitted,gv))
    target = out/'office_gt.json'
    tmp = target.with_suffix('.partial')
    tmp.write_text(json.dumps(res, indent=2, allow_nan=False))
    tmp.replace(target)
    return res


if __name__ == '__main__':
    run(ROOT / 'outputs/key4_effect_v2/blind_timing')
