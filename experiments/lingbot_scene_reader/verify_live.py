"""Post-hoc live/cached parity check; labels enter scoring only, never live inference."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluate import rotation_degrees


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--live', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--validation', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    meta = json.loads((a.live/'metadata.json').read_text())
    if meta['status'] != 'complete':
        raise ValueError('Live execution incomplete')
    ref = torch.load(a.cache, map_location='cpu', weights_only=True, mmap=True)
    prediction = np.load(a.live/'predictions.npz')
    keys = ref['key_ids'].numpy()
    key_checks = dict(
        pose=np.array_equal(prediction['poses_c2w'][keys], ref['poses'][keys].numpy()),
        intrinsics=np.array_equal(prediction['intrinsics'][keys], ref['intrinsics'][keys].numpy()),
        depth_fp16=np.array_equal(prediction['depth'][keys].astype(np.float16), ref['depth'][keys].numpy()),
    )
    if not all(key_checks.values()):
        raise RuntimeError(f'Keyframe parity failed: {key_checks}')
    rows = []
    for i in range(8, len(prediction['frame_ids'])):
        if i in keys:
            continue
        anchor = keys[keys < i][-1]
        scale = ref['depth'][anchor].float().median()
        pose = torch.from_numpy(prediction['poses_c2w'][i])
        target = ref['poses'][i]
        depth = torch.from_numpy(prediction['depth'][i])
        target_depth = ref['depth'][i].float()
        rows.append(dict(query_id=i,
                         depth_teacher_absrel=float(((depth-target_depth).abs()/target_depth).mean()),
                         rotation_teacher_deg=float(rotation_degrees(pose[:3,:3], target[:3,:3])),
                         translation_teacher_anchor_scale_l2=float((pose[:3,3]-target[:3,3]).norm()/scale)))
    means = {name: sum(row[name] for row in rows)/len(rows) for name in rows[0] if name != 'query_id'}
    offline = json.loads(a.validation.read_text())
    row = next(r for r in offline['per_scene'] if r['control']=='student' and r['scene']==meta['scene'])
    differences = {name: means[name]-row[name] for name in means}
    result = dict(status='complete', scope='post-hoc parity and teacher agreement; not GT or speed',
                  keyframe_checks=key_checks, ordinary_frames=len(rows), live_means=means,
                  live_minus_cached_batch_evaluation=differences,
                  note='Batch-one live and batched offline BF16 kernels can differ numerically.')
    (a.live/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
