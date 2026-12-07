"""Compare robust and ROI outputs at identical registered GT pixels in a single native gauge."""
import json

import numpy as np

from common_keyframe_alignment import CLIPS, OUT, keyframe_reference, require_paired
from score_clip import registered_samples_for_image, sampled_pixels


POLICIES = ('robust.refresh', 'roi.spatial', 'roi.features')


def region_errors(mask, gt, predictions, scale):
    eligible = mask & np.isfinite(gt) & (gt > 0)
    truth = gt[eligible]
    frame = np.nonzero(eligible)[0]
    reference = np.abs(scale * predictions['robust.refresh'][eligible].astype(np.float64) - truth)
    result = dict(rgb_pixels=int(mask.sum()), gt_pixels=len(truth),
                  frames_with_gt=int(eligible.any(axis=(1,2)).sum()), methods={})
    for name, depth in predictions.items():
        z = depth[eligible].astype(np.float64) * scale
        if not (np.isfinite(z) & (z > 0)).all():
            raise ValueError(f'{name} has missing depths on the paired GT domain')
        err = np.abs(z-truth)
        frame_delta = np.bincount(frame, weights=(err-reference)/truth, minlength=len(gt))
        frame_delta = frame_delta[eligible.any(axis=(1,2))]
        result['methods'][name] = dict(absrel=float((err/truth).mean()) if len(err) else None,
                                       mae_m=float(err.mean()) if len(err) else None,
                                       frames_absrel_vs_robust=dict(lower=int((frame_delta<0).sum()),
                                                                    equal=int((frame_delta==0).sum()),
                                                                    higher=int((frame_delta>0).sum())))
    return result


def compare_masks(first, second):
    delta = first ^ second
    return dict(equal=not bool(delta.any()), mismatch_pixels=int(delta.sum()),
                mismatch_frames=int(delta.any(axis=(1,2)).sum()),
                spatial_pixels=int(first.sum()), feature_pixels=int(second.sum()))


def evaluate(split, sequence):
    meta, manifest, raw_ids, _, _, _, alignment = keyframe_reference(split, sequence)
    scale = alignment[0]
    offsets = np.arange(len(raw_ids))
    ids = raw_ids[offsets%4 == (offsets//4)%4]
    expected = (len(ids), 36, 64)
    masks = {}
    predictions = {}
    for method in POLICIES:
        folder = OUT / split / method / sequence
        require_paired(folder, meta)
        with np.load(folder/'depth_samples.npz') as sample:
            np.testing.assert_array_equal(sample['ids'], ids)
            predictions[method] = sample['depth']
            if predictions[method].shape != expected:
                raise ValueError(f'Unexpected depth grid from {folder}')
            if method=='robust.refresh':
                robust_holes = sample['confidence'] <= 0
            else:
                masks[method] = {}
                for key in ('repair_mask','warp_holes'):
                    mask = sample[key]
                    if mask.dtype != np.bool_ or mask.shape != expected:
                        raise ValueError(f'Invalid {key} in {folder}')
                    masks[method][key] = mask
    spatial, features = masks['roi.spatial'], masks['roi.features']
    checks = {name: compare_masks(spatial[name],features[name]) for name in spatial}
    checks['robust_holes_mismatch'] = {
        method: int((values['warp_holes'] ^ robust_holes).sum()) for method,values in masks.items()
    }
    repair = spatial['repair_mask'] & features['repair_mask']
    holes = spatial['warp_holes'] & features['warp_holes']
    outside = ~(spatial['repair_mask'] | features['repair_mask'])
    no_hole = ~(spatial['warp_holes'] | features['warp_holes'])
    regions = dict(repair_mask=repair, warp_holes=holes, repaired_warp_holes=repair & holes,
                   repaired_nonholes=repair & no_hole, unrepaired_warp_holes=holes & outside,
                   all=np.ones(expected,dtype=bool))
    _, _, u, v = sampled_pixels()
    gt = np.stack([registered_samples_for_image(manifest['images'][i],u,v) for i in ids])
    outside_diff = {method:int((depth[outside]!=predictions['robust.refresh'][outside]).sum())
                    for method,depth in predictions.items() if method != 'robust.refresh'}
    return dict(split=split,sequence=sequence,sampled_frames=len(ids),common_keyframe_scale=scale,
                mask_comparison=checks, outside_repair_depth_mismatch_pixels=outside_diff,
                regions={name:region_errors(mask,gt,predictions,scale) for name,mask in regions.items()})


if __name__ == '__main__':
    out=dict(scale='Sim(3) fitted only to native keyframe camera centers',
             sample='Phase-rotated frames; 36x64 sampled pixels. Regions use the intersection of the two ROI masks. All methods share every GT-valid pixel in each region.',
             clips=[evaluate(split,sequence) for split,sequence in CLIPS])
    (OUT/'roi_paired_audit.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
