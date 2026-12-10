"""Calibrated, depth-aware relative pose for a surviving LK track."""
import numpy as np

from .geometry import sample_points


def _camera(K, shape):
    height, width = shape
    return {
        'model': 'PINHOLE', 'width': width, 'height': height,
        'params': [K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
    }


def estimate(source_uv, source_xyz, target_uv, depth, valid, source_K, target_K, seed):
    from poselib import estimate_monodepth_relative_pose

    target_xyz, keep = sample_points(depth, valid, target_uv, target_K)
    count = len(target_xyz)
    if count < 24:
        return None, 0

    x1 = np.ascontiguousarray(source_uv[keep], dtype=np.float64)
    x2 = np.ascontiguousarray(target_uv[keep], dtype=np.float64)
    xyz = source_xyz[keep]
    d1 = np.ascontiguousarray(xyz[:, 2], dtype=np.float64)
    d2 = np.ascontiguousarray(target_xyz[:, 2], dtype=np.float64)
    camera1 = _camera(source_K, depth.shape)
    camera2 = _camera(target_K, depth.shape)
    options = {
        'max_errors': [16., 2.],
        'estimate_shift': False,
        'ransac': {'min_iterations': 1, 'max_iterations': 120,
                   'success_prob': .995, 'seed': seed},
        'bundle': {'loss_type': 'TRUNCATED_CAUCHY'},
    }
    geometry, info = estimate_monodepth_relative_pose(
        x1, x2, d1, d2, camera1, camera2, options
    )
    transform = np.eye(4)
    transform[:3, :3] = geometry.pose.R
    transform[:3, 3] = geometry.pose.t
    if not (np.isfinite(transform).all() and np.isfinite(geometry.scale) and geometry.scale > 0):
        return None, 0

    inliers = np.asarray(info['inliers'], dtype=bool)
    if inliers.shape != (count,):
        return None, 0
    # PoseLib expresses translation in the first depth map's units. Its scale
    # aligns the second depth map and does not rescale the returned rigid pose.
    projected_xyz = xyz @ transform[:3, :3].T + transform[:3, 3]
    in_front = projected_xyz[:, 2] > 1e-5
    homogeneous = projected_xyz @ target_K.T
    xy = homogeneous[:, :2] / np.where(in_front, homogeneous[:, 2], 1.)[:, None]
    errors = np.linalg.norm(xy - x2, axis=1)
    keep = inliers & in_front & np.isfinite(errors) & (errors <= 3.)
    n = int(keep.sum())
    if n < max(24, .25 * count):
        return None, n
    h, w = depth.shape
    q = x2[keep]
    cells = (q[:, 0] * 4 / w).astype(int) + 4 * (q[:, 1] * 3 / h).astype(int)
    if len(np.unique(cells)) < 4 or np.median(errors[keep]) > 1.75:
        return None, n
    return transform, n
