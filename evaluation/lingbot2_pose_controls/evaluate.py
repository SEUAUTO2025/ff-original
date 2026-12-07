"""CPU pose controls on every saved native LingBot sequence, without inference."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / 'evaluation/lingbot2_vs_abot_20261130'
sys.path.insert(0, str(BENCH))
from score import pose_score

POLICIES = ('native', 'native_bracket', 'anchor_constant_velocity')
EDGES = ('commit_to_commit', 'commit_to_read', 'read_to_commit', 'read_to_read')
METRICS = ('ate_m', 'rpe_translation_m', 'rpe_rotation_deg')


def predict(poses, ids, policy, recent):
    out = np.array(poses, dtype=np.float64, copy=True)
    if policy == 'native':
        return out
    mask = np.zeros(len(out), dtype=bool)
    mask[ids] = True
    for slot, k in enumerate(ids):
        end = ids[slot + 1] if slot + 1 < len(ids) else len(out)
        if end <= k + 1:
            continue
        if policy == 'anchor_constant_velocity':
            if slot == 0:
                out[k+1:end] = poses[k]
                continue
            prev = ids[slot-1]
            # At k, translation and body-frame angular velocity are estimated
            # only from the two latest full-read commits. Frame spacing matches
            # the inference implementation (raw frame IDs).
            step = (np.arange(k+1, end)-k)/(k-prev)
            rot = Rotation.from_matrix(poses[k,:3,:3])
            old_rot = Rotation.from_matrix(poses[prev,:3,:3])
            angular_delta = (old_rot.inv()*rot).as_rotvec()
            out[k+1:end,:3,:3] = (rot*Rotation.from_rotvec(step[:,None]*angular_delta)).as_matrix()
            out[k+1:end,:3,3] = poses[k,:3,3] + step[:,None]*(poses[k,:3,3]-poses[prev,:3,3])
        elif policy == 'native_bracket':
            if slot < 8 + recent or k == 0 or mask[k-1]:
                continue
            # First application is at k+1; no earlier pose gets revised.
            left = Rotation.from_matrix(poses[k-1,:3,:3])
            right = Rotation.from_matrix(poses[k+1,:3,:3])
            midpoint = left*Rotation.from_rotvec((left.inv()*right).as_rotvec()*0.5)
            xyz = (poses[k-1,:3,3]+poses[k+1,:3,3])*0.5
            adjust = Rotation.from_matrix(poses[k,:3,:3])*midpoint.inv()
            out[k+1:end,:3,:3] = adjust.as_matrix() @ poses[k+1:end,:3,:3]
            out[k+1:end,:3,3] = adjust.apply(poses[k+1:end,:3,3]-xyz) + poses[k,:3,3]
        else:
            raise ValueError(policy)
    np.testing.assert_array_equal(out[ids], poses[ids])
    return out


def rmse(values):
    return float(np.mean(values**2)**0.5)


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def aggregate(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r['dataset'], r['policy']), []).append(r)
    result = []
    for (dataset, policy), group in groups.items():
        summary = dict(dataset=dataset, policy=policy, sequences=len(group),
                       frames=sum(r['frames'] for r in group))
        for metric in METRICS:
            summary[metric] = float(np.mean([r[metric] for r in group]))
        for edge in EDGES:
            ns = np.array([r[f'{edge}_n'] for r in group])
            good = ns > 0
            summary[f'{edge}_n'] = int(ns.sum())
            for metric in ['rpe_translation_m','rpe_rotation_deg']:
                values = np.array([r[f'{edge}_{metric}'] or 0 for r in group])
                summary[f'{edge}_{metric}'] = float(np.mean(values[good])) if good.any() else None
        result.append(summary)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--recent', type=int, default=16)
    parser.add_argument('--out', type=Path, default=ROOT/'outputs/lingbot2_pose_controls')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    rows, provenance = [], []
    for dataset in ('kitti', 'vbr', '7scenes'):
        for path in sorted((BENCH/'results'/dataset).glob('*/lingbot2/poses_raw.npy')):
            scene = path.parents[1].name
            run = json.loads((path.parent/'inference.json').read_text())
            m = json.loads((BENCH/'data'/dataset/scene/'manifest.json').read_text())
            assert m['frame_list_sha256'] == run['frame_list_sha256']
            ids = np.array(run['native']['persistent_raw_ids'])
            poses = np.load(path).astype('float64')
            gt = np.load(m['gt'])
            assert len(poses) == run['frames'] == m['frames'] and len(gt) == len(poses)
            assert np.all(np.diff(ids)>0) and ids[0]==0 and ids[-1]<len(poses)
            mask = np.zeros(len(poses), dtype=bool)
            mask[ids] = True
            edge_ids = 2*(~mask[:-1]).astype(int) + (~mask[1:]).astype(int)
            dest = args.out/dataset/scene
            dest.mkdir(exist_ok=True,parents=True)
            provenance.append(dict(dataset=dataset,scene=scene,
                                   poses=str(path.relative_to(ROOT)), frames_sha256=m['frame_list_sha256'],
                                   poses_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                   commits=len(ids)))
            prior = json.loads((path.parent/'metrics.json').read_text())['pose']
            for policy in POLICIES:
                pred = predict(poses, ids, policy, args.recent)
                metrics, aligned, _, ae, tr, rr = pose_score(pred, gt)
                if policy == 'native':
                    np.testing.assert_allclose([metrics[k] for k in METRICS], [prior[k] for k in METRICS],
                                               rtol=1e-9,atol=2e-9)
                row = dict(dataset=dataset, scene=scene, policy=policy, frames=len(poses),
                           commits=len(ids), **metrics)
                for i, name in enumerate(EDGES):
                    keep = edge_ids == i
                    row[f'{name}_n'] = int(keep.sum())
                    row[f'{name}_rpe_translation_m'] = rmse(tr[keep]) if keep.any() else None
                    row[f'{name}_rpe_rotation_deg'] = rmse(rr[keep]) if keep.any() else None
                np.savez_compressed(dest/(policy+'.npz'), raw=pred.astype('float32'),
                                    aligned=aligned.astype('float32'), commit=mask,
                                    ate_m=ae, rpe_translation_m=tr, rpe_rotation_deg=rr)
                rows.append(row)
    expected = {'kitti':11, 'vbr':7, '7scenes':7}
    assert all(sum(p['dataset']==k for p in provenance)==v for k,v in expected.items())
    write_csv(args.out/'per_scene.csv', rows)
    write_csv(args.out/'per_dataset.csv', aggregate(rows))
    (args.out/'provenance.json').write_text(json.dumps(dict(recent=args.recent, sources=provenance),
                                                      indent=2)+'\n')


if __name__ == '__main__':
    main()
