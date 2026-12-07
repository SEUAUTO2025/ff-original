"""Fit one Sim(3) on native keyframe centers and apply it unchanged to all candidates."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from score_clip import BASE, depth_score
from score import sim3, transform


OUT = Path(__file__).resolve().parents[2] / 'outputs/lingbot2_target_speed'
CLIPS = (('paired1', '7scenes/office'), ('heldout1', '7scenes/stairs'), ('kitchen1','7scenes/redkitchen'))
POLICIES = ('native', 'robust.refresh', 'epi.consensus', 'epi.fast_direction', 'epi.planar_guard',
            'roi.spatial', 'roi.features')


def keyframe_reference(split, sequence):
    baseline = OUT / split / 'native' / sequence
    meta = json.loads((baseline / 'meta.json').read_text())
    ids = np.asarray(meta['raw_ids'])
    commits = set(meta['commit_ids'])
    selected = np.isin(ids, list(commits))
    manifest = json.loads((BASE / 'data' / sequence / 'manifest.json').read_text())
    gt = np.load(manifest['gt'])[ids]
    native = np.load(baseline / 'poses.npy')
    alignment = sim3(native[selected, :3, 3], gt[selected, :3, 3])
    return meta, manifest, ids, gt, native, selected, alignment


def require_paired(folder, reference):
    variant = json.loads((folder / 'meta.json').read_text())
    for key in ('sequence', 'raw_ids', 'commit_ids', 'warmup_start'):
        if variant[key] != reference[key]:
            raise ValueError(f'Input mismatch for {key} in {folder}')


def keyframe_difference(native, poses, selected, scale):
    ref=native[selected,:3,:]
    variant=poses[selected,:3,:]
    centers=ref[:,:,3]
    offset=variant[:,:,3]-centers
    r0=Rotation.from_matrix(ref[:,:,:3])
    r1=Rotation.from_matrix(variant[:,:,:3])
    return dict(exact_centers=int(np.all(offset==0,axis=1).sum()),
                exact_rotations=int(np.all(ref[:,:,:3]==variant[:,:,:3],axis=(1,2)).sum()),
                max_center_distance_m=float(scale*np.linalg.norm(offset,axis=1).max()),
                max_rotation_difference_deg=float(np.rad2deg((r0.inv()*r1).magnitude()).max()))


def evaluate(split, sequence, policies=POLICIES):
    meta, manifest, ids, gt, native, selected, alignment = keyframe_reference(split, sequence)
    scale, rotate, translate = alignment
    commits = set(meta['commit_ids'])
    for policy in policies:
        folder = OUT / split / policy / sequence
        require_paired(folder,meta)
        poses = np.load(folder / 'poses.npy').astype('float64')
        difference=keyframe_difference(native, poses, selected, scale)
        poses[:, :3, 3] = transform(poses[:, :3, 3], scale, rotate, translate)
        poses[:, :3, :3] = rotate @ Rotation.from_matrix(poses[:, :3, :3]).as_matrix()
        with np.load(folder / 'depth_samples.npz') as dense:
            depth = depth_score(dense, ids, manifest['images'], gt, poses, scale, commits, policy)
        yield dict(split=split, sequence=sequence, policy=policy,
                   common_keyframe_scale=scale, commit_frames=int(selected.sum()),
                   native_keyframe_comparison=difference,
                   f1_05_percent=depth['cloud_trajectory_sim3']['f1_05_percent'],
                   absrel_valid=depth['absrel_valid'])


if __name__ == '__main__':
    records = []
    for split,sequence in CLIPS:
        policies = ('native','robust.refresh','roi.spatial','roi.features') if split=='kitchen1' else POLICIES
        records.extend(evaluate(split,sequence,policies))
    (OUT / 'common_keyframe_alignment.json').write_text(json.dumps(records, indent=2) + '\n')
