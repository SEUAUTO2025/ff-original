"""Depth fidelity on the original 7Scenes RGB pixel grid, with explicit prediction coverage."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parents[1] / 'lingbot2_vs_abot_20261130'
sys.path.insert(0, str(BASE))
from score import registered_depth


def registered_samples(image_path):
    color = Path(image_path)
    depth = color.with_name(color.name.replace('.color.png', '.depth.png'))
    y, x = np.mgrid[64:416:4, 4:636:4]
    return registered_depth(depth)[y,x].ravel(), x.ravel(), y.ravel()


def sample_output(depth_hw, x, y):
    """Sample 512×288 outputs using the same cv2 nearest mapping as sample_local."""
    import cv2

    depth_hw = np.asarray(depth_hw, np.float32).squeeze()
    if depth_hw.shape != (288,512):
        raise ValueError(f'Expected prediction in native output coordinates, got {depth_hw.shape}')
    xs = ((x + .5)*.8 - .5).astype('float32')
    ys = ((y + .5)*.8 - .5 - 48).astype('float32')
    return cv2.remap(depth_hw, xs.reshape(-1,1), ys.reshape(-1,1), cv2.INTER_NEAREST).ravel()


class DepthAudit:
    """Aggregate weighted, per-pixel metrics. Any missing output counts as a delta1 failure."""

    def __init__(self):
        self.gt = self.valid = self.accurate = self.frames = 0
        self.total_relative = self.total_squared = 0.

    def add(self, truth, prediction, scale, support=None):
        gt = np.asarray(truth).reshape(-1)
        z = np.asarray(prediction).reshape(-1) * scale
        if z.shape != gt.shape or not np.isfinite(scale) or scale <= 0:
            raise ValueError('Shape mismatch or invalid scale')
        eligible = np.isfinite(gt) & (gt > 0)
        valid = eligible & np.isfinite(z) & (z > 0)
        if support is not None:
            valid &= np.asarray(support, bool).reshape(gt.shape)
        self.gt += int(eligible.sum())
        self.valid += int(valid.sum())
        delta = z[valid] - gt[valid]
        ratio = z[valid] / gt[valid]
        self.total_relative += float((np.abs(delta) / gt[valid]).sum(dtype=np.float64))
        self.total_squared += float(np.square(delta).sum(dtype=np.float64))
        self.accurate += int(((ratio < 1.25) & (ratio > .8)).sum())
        self.frames += 1

    def result(self):
        return dict(frames=self.frames, gt_pixels=self.gt, predicted_valid=self.valid,
                    coverage=self.valid/self.gt if self.gt else None,
                    delta1_all_gt=self.accurate/self.gt if self.gt else None,
                    absrel_valid=self.total_relative/self.valid if self.valid else None,
                    rmse_valid_m=np.sqrt(self.total_squared/self.valid) if self.valid else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('manifest', type=Path)
    ap.add_argument('dense', type=Path, help='Directory with per-frame npz in the original evaluation format')
    ap.add_argument('--start', required=True, type=int, help='First raw image ID, inclusive')
    ap.add_argument('--stop', required=True, type=int, help='Last raw image ID, exclusive')
    ap.add_argument('--scale', required=True, type=float, help='One Sim(3) scale fixed across the segment')
    args=ap.parse_args()
    paths=json.loads(args.manifest.read_text())['images']
    if not 0 <= args.start < args.stop <= len(paths):
        raise ValueError('Invalid raw frame interval')
    audit=DepthAudit()
    for i in range(args.start,args.stop):
        if i%5: continue
        truth,x,y=registered_samples(paths[i])
        with np.load(args.dense/f'{i:06d}.npz') as sample:
            assert int(sample['frame'])==i
            np.testing.assert_array_equal(sample['x'], x)
            np.testing.assert_array_equal(sample['y'], y)
            audit.add(truth,sample['local_points'][:,2],args.scale,
                      support=sample.get('support'))
    print(json.dumps(dict(scale=args.scale,start=args.start,stop=args.stop,**audit.result()),indent=2))


if __name__=='__main__':
    main()
