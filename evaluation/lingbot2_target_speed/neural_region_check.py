"""Offline depth routing diagnostic using two actual neural predictions for the same RGB."""
import json
import numpy as np

from common_keyframe_alignment import OUT, keyframe_reference, require_paired
from score_clip import registered_samples_for_image, sampled_pixels


def tiles(values):
    return values.reshape(-1, 6, 6, 8, 8).transpose(0, 1, 3, 2, 4).reshape(-1, 48, 48)


def main():
    seq = '7scenes/office'
    split = 'paired1'
    meta, manifest, _, _, native_poses, selected, alignment = keyframe_reference(split, seq)
    low_dir = OUT / split / 'grid.mixed_320' / seq
    require_paired(low_dir, meta)
    pose_delta = np.abs(np.load(low_dir / 'poses.npy')[selected] - native_poses[selected]).max()
    with np.load(low_dir / 'depth_samples.npz') as low, np.load(OUT / split / 'native' / seq / 'depth_samples.npz') as high:
        np.testing.assert_array_equal(low['ids'], high['ids'])
        keep = ~np.isin(low['ids'], meta['commit_ids'])
        ids = low['ids'][keep]
        low_depth = low['depth'][keep].astype(float) * alignment[0]
        high_depth = high['depth'][keep].astype(float) * alignment[0]
        confidence = low['confidence'][keep]
    _, _, u, v = sampled_pixels()
    truth = np.stack([registered_samples_for_image(manifest['images'][i], u, v) for i in ids])
    valid = np.isfinite(truth) & (truth > 0)
    assert np.isfinite(low_depth).all() and np.isfinite(high_depth).all() and np.isfinite(confidence).all()
    def summed_error(depth):
        errors = np.zeros_like(depth)
        errors[valid] = np.abs(depth[valid] - truth[valid]) / truth[valid]
        return tiles(errors).sum(axis=2)
    errors = summed_error(low_depth)
    full_errors = summed_error(high_depth)
    gain = errors - full_errors
    budget = 5
    n_valid = int(valid.sum())
    def percent(total):
        return 100. * float(total) / n_valid
    def upgraded(order):
        savings = np.take_along_axis(gain, order[:, :budget], axis=1).sum(axis=1)
        return {'absrel_percent': percent(errors.sum()-savings.sum()),
                'frames_improved': int((savings>0).sum()), 'frames_worse':int((savings<0).sum())}
    result = dict(sequence=seq, sampled_read_frames=len(ids), valid_gt_pixels=n_valid,
                  native_scale=float(alignment[0]), max_abs_keyframe_pose_difference=float(pose_delta),
                  tiles_per_frame=48, tiles_upgraded=budget, tile_hw=[48,64],
                  low_only=percent(errors.sum()), high_only=percent(full_errors.sum()),
                  expected_uniform_random=percent(errors.sum()-budget/48*gain.sum()),
                  lowest_lowres_confidence=upgraded(np.argsort(tiles(confidence).mean(axis=2), axis=1,kind='stable')),
                  best_with_gt=upgraded(np.argsort(-gain,axis=1,kind='stable')),
                  scope='Pixel-weighted AbsRel on registered depth; spliced complete neural outputs, not sparse inference or latency.')
    target=OUT/'neural_region_check.json'
    target.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(target.read_text())


if __name__=='__main__':
    main()
