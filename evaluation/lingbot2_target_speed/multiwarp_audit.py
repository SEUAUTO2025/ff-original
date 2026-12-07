"""Score three methods on the pixels actually repaired by multiwarp.visible."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from common_keyframe_alignment import CLIPS, OUT, evaluate as aligned_clouds, keyframe_reference, require_paired
from roi_paired_audit import region_errors
from score_clip import registered_samples_for_image, sampled_pixels


MULTIWARP = 'multiwarp.visible'
ROI = 'roi.features'
REFERENCE = 'robust.refresh'
METHODS = (REFERENCE, MULTIWARP, ROI)


def evaluate_clip(split, sequence):
    meta, manifest, raw_ids, _, _, _, alignment = keyframe_reference(split, sequence)
    offsets = np.arange(len(raw_ids))
    ids = raw_ids[offsets % 4 == (offsets // 4) % 4]
    _, _, u, v = sampled_pixels()
    shape = (len(ids), *u.shape)
    depths, repairs = {}, {}
    for method in METHODS:
        folder = OUT / split / method / sequence
        require_paired(folder, meta)
        with np.load(folder / 'depth_samples.npz') as saved:
            np.testing.assert_array_equal(saved['ids'], ids)
            depths[method] = saved['depth']
            if depths[method].shape != shape:
                raise ValueError(f'Incorrect depth grid in {folder}')
            if method != REFERENCE:
                repair = saved['repair_mask']
                if repair.shape != shape or repair.dtype != np.bool_:
                    raise ValueError(f'Incorrect repair mask in {folder}')
                repairs[method] = repair
    gt = np.stack([registered_samples_for_image(manifest['images'][i], u, v) for i in ids])
    mask = repairs[MULTIWARP]
    valid_gt = np.isfinite(gt) & (gt > 0)
    scale = alignment[0]
    local = region_errors(mask, gt, depths, scale)
    # Also report head-to-head frame wins on the exact same multiwarp target pixels.
    pair = {REFERENCE: depths[ROI], MULTIWARP: depths[MULTIWARP]}
    comparison = region_errors(mask, gt, pair, scale)['methods'][MULTIWARP]['frames_absrel_vs_robust']
    overlap = mask & repairs[ROI]
    cloud = {entry['policy']: entry['f1_05_percent']
             for entry in aligned_clouds(split, sequence, ('native', *METHODS))}
    return dict(split=split, sequence=sequence, sampled_frames=len(ids), common_keyframe_scale=scale,
                actual_multiwarp_repair=local, multiwarp_frames_absrel_vs_roi_features=comparison,
                overlap_with_roi_features=dict(rgb_pixels=int(overlap.sum()), gt_pixels=int((overlap & valid_gt).sum())),
                whole_cloud_f1_05_percent=cloud)


if __name__ == '__main__':
    out = dict(mask='multiwarp.visible saved repair_mask; every local method uses all GT-valid samples on that mask',
               frame_comparison='Frames with any GT-valid repaired sample; winners have lower mean per-frame AbsRel',
               alignment='One Sim(3) per clip, fitted to native keyframe centers; identical scale for all metric depths and clouds',
               clips=[evaluate_clip(split, seq) for split, seq in CLIPS])
    result = OUT / 'multiwarp_paired_audit.json'
    with NamedTemporaryFile('w', dir=OUT, delete=False) as temp:
        temp.write(json.dumps(out, indent=2, allow_nan=False) + '\n')
    Path(temp.name).replace(result)
    print(result)
