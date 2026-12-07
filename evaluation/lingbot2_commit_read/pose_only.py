"""Use the existing pose scorer without requesting indoor point-cloud export."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'lingbot2_vs_abot_20261130'))
from score import pose_score, save_tum, dump

manifest_path, out = map(Path, sys.argv[1:])
manifest = json.loads(manifest_path.read_text())
gt = np.load(manifest['gt'])
for label in 'ABCD':
    folder = out/label
    poses = np.load(folder/'poses_raw.npy')
    metrics, aligned, alignment, ate, tr, rr = pose_score(poses, gt)
    np.save(folder/'poses_aligned.npy', aligned)
    np.savez(folder/'pose_errors.npz', ate=ate, rpe_translation=tr, rpe_rotation_deg=rr)
    save_tum(folder/'trajectory_aligned.tum', aligned)
    dump(folder/'pose_alignment.json', dict(scale=alignment[0], rotation=alignment[1].tolist(),
                                           translation=alignment[2].tolist()))
    dump(folder/'metrics.json', dict(pose=metrics, frames=len(gt), scene=manifest['scene']))
