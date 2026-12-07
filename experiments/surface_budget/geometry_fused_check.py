"""Check fused map evaluation using known camera, support, and similarity transforms."""
import json

import numpy as np
from scipy.spatial.transform import Rotation

from geometry_fused import calc
from geometry_points import OUT, open_sequence, put


def apply_gauge(poses, rotation, scale, shift):
    moved = poses.copy().astype(float)
    moved[..., :3, :3] = rotation @ poses[..., :3, :3]
    moved[..., :3, 3] = scale * (poses[..., :3, 3] @ rotation.T) + shift
    return moved


def run():
    gt = dict(np.load(OUT / 'pumpkin_seq-07_16.npz'))
    seq = open_sequence('7scenes/pumpkin_seq-07')
    warm = int(gt['ids'][0] - 1)
    warm_depth = seq.frame(warm).depth[4::8, 4::8].astype(float)
    ideal = dict(ids=gt['ids'], warm_id=np.array([warm]), warm_z=warm_depth,
                 warm_pose=seq.poses[warm], pose=gt['c2w'], z=gt['depth'].astype(float),
                 K=gt['K'])
    rot = Rotation.from_euler('zyx', [32., -24., 11.], degrees=True).as_matrix()
    factor = 1.7
    shift = np.array([2.1, -0.3, 1.3])
    changed = dict(ideal, warm_z=warm_depth * factor, z=ideal['z'] * factor,
                   warm_pose=apply_gauge(ideal['warm_pose'], rot, factor, shift),
                   pose=apply_gauge(ideal['pose'], rot, factor, shift))
    cases = {}
    for name, data in [('exact_rgbd', ideal), ('similarity_gauge', changed)]:
        result = calc(data, data, gt, seq)
        for section in ('entire', 'gt_observed_rays', 'novel'):
            for metric in ('precision_pct', 'recall_pct', 'f1_pct'):
                np.testing.assert_allclose(result[section][metric], 100., atol=1e-10)
        cases[name] = result
    missing = dict(ideal, support=np.zeros_like(ideal['z'], dtype=bool))
    result = calc(missing, ideal, gt, seq)
    assert result['novel']['gt'] == cases['exact_rgbd']['novel']['gt']
    assert result['novel']['pred'] == 0 and result['novel']['recall_pct'] == 0
    cases['no_supported_points'] = result
    put(OUT / 'fused_checks.json', json.dumps(cases, indent=2))


if __name__ == '__main__':
    run()
