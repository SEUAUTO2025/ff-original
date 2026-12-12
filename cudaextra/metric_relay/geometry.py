"""Pixel-coordinate geometry adapted from experiments/relay_round1/shared.py."""
import cv2
import numpy as np
import torch


def gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def corners(image, maximum=600):
    xy = cv2.goodFeaturesToTrack(image, maximum, .01, 7, blockSize=5)
    return np.empty((0, 2), np.float32) if xy is None else xy[:, 0]


def lk(previous, current, xy):
    if previous.shape != current.shape:
        raise ValueError('LK images must have the same processed geometry')
    if len(xy) == 0:
        return np.empty((0, 2), np.float32), np.zeros(0, bool)
    end, status, error = cv2.calcOpticalFlowPyrLK(
        previous, current, np.ascontiguousarray(xy, dtype=np.float32).reshape(-1, 1, 2),
        None, winSize=(21, 21), maxLevel=3, criteria=(3, 18, .02))
    if end is None:
        return np.zeros_like(xy), np.zeros(len(xy), bool)
    h, w = current.shape
    uv = end[:, 0]
    valid = ((status[:, 0] > 0) & (error[:, 0] < 32) & np.isfinite(uv).all(1)
             & (uv[:, 0] > 1) & (uv[:, 0] < w - 2)
             & (uv[:, 1] > 1) & (uv[:, 1] < h - 2))
    return uv, valid


def backproject(uv, depth, K):
    """Depth is camera Z in metres, never ray length or inverse depth."""
    uv = np.asarray(uv, np.float64)
    rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T
    return (rays * (np.asarray(depth) / rays[:, 2])[:, None]).astype(np.float32)


def sample_points(depth, valid, uv, K):
    h, w = depth.shape
    ij = np.rint(uv).astype(int)
    keep = ((ij[:, 0] >= 0) & (ij[:, 0] < w) & (ij[:, 1] >= 0) & (ij[:, 1] < h))
    ix = np.clip(ij[:, 0], 0, w - 1); iy = np.clip(ij[:, 1], 0, h - 1)
    if torch.is_tensor(depth):
        gx = torch.as_tensor(ix, device=depth.device)
        gy = torch.as_tensor(iy, device=depth.device)
        # Only sparse LK samples cross to the CPU; the dense depth stays on GPU.
        samples = torch.stack((depth[gy, gx], valid[gy, gx].float())).cpu().numpy()
        z, sampled_valid = samples[0], samples[1].astype(bool)
    else:
        z, sampled_valid = depth[iy, ix], valid[iy, ix]
    keep &= sampled_valid & np.isfinite(z) & (z > 1e-5)
    return backproject(uv[keep], z[keep], K), keep


def pnp(points, uv, K, shape, seed=42):
    """Return source-3D -> target-camera transform, plus inlier count."""
    if len(points) < 24:
        return None, 0
    cv2.setRNGSeed(seed)
    X = np.ascontiguousarray(points, np.float64)
    q = np.ascontiguousarray(uv, np.float64)
    K = np.ascontiguousarray(K, np.float64)
    try:
        ok, r, t, ids = cv2.solvePnPRansac(
            X, q, K, None, iterationsCount=120, reprojectionError=3.,
            confidence=.995, flags=cv2.SOLVEPNP_AP3P)
        if not ok or ids is None:
            return None, 0
        ix = ids[:, 0]; n = len(ix)
        if n < max(24, .25 * len(X)):
            return None, n
        h, w = shape
        cells = (q[ix, 0] * 4 / w).astype(int) + 4 * (q[ix, 1] * 3 / h).astype(int)
        if len(np.unique(cells)) < 4:
            return None, n
        r, t = cv2.solvePnPRefineLM(X[ix], q[ix], K, None, r, t)
        fit = cv2.projectPoints(X[ix], r, t, K, None)[0][:, 0]
        R = cv2.Rodrigues(r)[0]
        if (not np.isfinite(fit).all() or np.median(np.linalg.norm(fit-q[ix], axis=1)) > 1.75
                or np.mean((X[ix] @ R.T + t[:, 0])[:, 2] > 0) < .95):
            return None, n
    except cv2.error:
        return None, 0
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t[:, 0]
    return T, n


class DepthProjector:
    """Nearest visible surface, four-neighbour splatting; holes stay invalid."""
    def __init__(self, depth, valid, K, device, pixel_grid=None):
        self.device = device
        h, w = depth.shape
        depth = torch.as_tensor(depth, device=device, dtype=torch.float32)
        valid = torch.as_tensor(valid, device=device, dtype=torch.bool)
        if pixel_grid is None or pixel_grid.shape[1:] != (h, w):
            y, x = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                                  torch.arange(w, device=device, dtype=torch.float32), indexing='ij')
            pixel_grid = torch.stack((x, y, torch.ones_like(x)))
        self.pixel_grid = pixel_grid
        inverse_K = torch.as_tensor(np.linalg.inv(K), device=device, dtype=torch.float32)
        rays = inverse_K @ pixel_grid.reshape(3, -1)
        rays = rays / rays[2:3]
        points = rays * depth.reshape(1, -1)
        # Retain a fixed-size dense grid; invalid source pixels never splat.
        self.xyz = torch.where(valid.reshape(1, -1), points, float('nan'))
        self._cuda_splat = None
        if self.xyz.is_cuda and torch.version.cuda is not None:
            try:
                from .cuda_projection import splat_depth
            except ModuleNotFoundError as exc:
                if exc.name != 'triton':
                    raise
            else:
                self._cuda_splat = splat_depth

    def project(self, transform, K, shape):
        h, w = shape
        T = torch.as_tensor(transform, device=self.device, dtype=torch.float32)
        k = torch.as_tensor(K, device=self.device, dtype=torch.float32)
        points = T[:3, :3] @ self.xyz + T[:3, 3:4]
        z = points[2]
        px = k @ points
        if self._cuda_splat is not None and h and w and z.numel():
            return self._cuda_splat(px, z, shape)

        x, y = px[0] / px[2], px[1] / px[2]
        finite = torch.isfinite(x) & torch.isfinite(y) & torch.isfinite(z) & (z > 1e-5)
        x = torch.where(finite, x, 0); y = torch.where(finite, y, 0)
        ix, iy = x.floor().long(), y.floor().long()
        buf = torch.full((h*w+1,), float('inf'), device=self.device)
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            u, v = ix+dx, iy+dy
            weight = (1-(x-u).abs()) * (1-(y-v).abs())
            keep = finite & (u >= 0) & (u < w) & (v >= 0) & (v < h) & (weight > .02)
            ids = torch.where(keep, v*w+u, h*w)
            buf.scatter_reduce_(0, ids, torch.where(keep, z, float('inf')), reduce='amin')
        depth = buf[:-1].reshape(h, w)
        valid = torch.isfinite(depth)
        coverage = float(valid.float().mean())
        return torch.where(valid, depth, 0), valid, coverage
