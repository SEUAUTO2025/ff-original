"""Signals available before deciding whether to commit the current RGB frame."""

import cv2
import numpy as np


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value)


class DISSignals:
    """Adjacent-frame backward DIS at reduced resolution, without learned flow refinement."""

    def __init__(self, max_width=160):
        if max_width < 16:
            raise ValueError("DIS max_width must be at least 16")
        self.max_width = max_width
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.previous = None

    def update(self, gray_or_rgb_uint8):
        """Return normalized displacement p95 and out-of-frame fraction, or None on initialization."""
        image = np.asarray(gray_or_rgb_uint8)
        if image.dtype != np.uint8:
            raise ValueError("supply an 8-bit grayscale or RGB image")
        if image.ndim == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        if image.ndim != 2 or min(image.shape) < 2:
            raise ValueError("expected a nonempty 2-D grayscale or HWC RGB image")
        height, width = image.shape
        if width > self.max_width:
            height = max(2, round(height * self.max_width / width))
            width = self.max_width
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        # The caller may reuse its input buffer on the next arrival.
        self.previous, previous = image.copy(order="C"), self.previous
        if previous is None or previous.shape != self.previous.shape or max(height, width) < 16:
            return None
        backward = self.dis.calc(self.previous, previous, None)
        if backward is None or not np.isfinite(backward).all():
            return None
        u, v = backward[..., 0], backward[..., 1]
        motion = np.hypot(u / (width - 1), v / (height - 1))
        y, x = np.ogrid[:height, :width]
        source_x, source_y = x + u, y + v
        # A nearest-sampled previous pixel remains in frame until its center is
        # more than half a pixel beyond the last integer sample location.
        outside = ((source_x < -0.5) | (source_x >= width - 0.5)
                   | (source_y < -0.5) | (source_y >= height - 0.5))
        return float(np.quantile(motion, 0.95)), float(outside.mean())


class CommittedCoverage:
    """Measure the footprint of the most recent persistent frame's genuine depth.

    Temporary A8 reads can change the tracking anchor without changing the map.
    Keep the committed anchor separately and use the provisional current c2w pose
    from LK/PnP. The occupied cells indicate projection support, not guaranteed
    visibility or ground-truth novelty. No scene depth from the current frame is
    used. Only subsampled anchor depth/confidence are transferred to the CPU.
    """

    def __init__(self, max_width=128, tile_grid=(6, 8), min_tile_support=0.6):
        if max_width < 1 or len(tile_grid) != 2 or min(tile_grid) < 1:
            raise ValueError("max_width and tile grid dimensions must be positive")
        if not 0 < min_tile_support <= 1:
            raise ValueError("min_tile_support must lie in (0, 1]")
        self.max_width = max_width
        self.tile_rows, self.tile_cols = tile_grid
        self.min_tile_support = min_tile_support
        self.world = None

    def set_anchor(self, depth, intrinsics, pose_c2w, confidence=None):
        """Install a genuine committed depth frame on the model's original pixel grid."""
        self.world = None
        plane = depth.squeeze()
        if plane.ndim != 2:
            raise ValueError("use the last frame of the prefix, or a single committed frame")
        height, width = plane.shape
        self.step = max(1, (width + self.max_width - 1) // self.max_width)
        self.x0 = min(self.step // 2, width - 1)
        self.y0 = min(self.step // 2, height - 1)
        sample = np.s_[self.y0::self.step, self.x0::self.step]
        z = _array(plane[sample])
        self.grid_shape = z.shape
        valid = np.isfinite(z) & (z > 0)
        if confidence is not None:
            conf = confidence.squeeze()
            if conf.shape != plane.shape:
                raise ValueError("confidence and depth must share the same image grid")
            c = _array(conf[sample])
            valid &= np.isfinite(c) & (c > 0)
        k = _array(intrinsics).reshape(3, 3)
        pose = _array(pose_c2w).reshape(4, 4)
        if (not np.any(valid) or not np.isfinite(k).all() or not np.isfinite(pose).all()
                or k[0, 0] <= 0 or k[1, 1] <= 0):
            return
        self.anchor_k = k.copy()
        iy, ix = np.nonzero(valid)
        u = ix * self.step + self.x0
        v = iy * self.step + self.y0
        z = z[valid]
        xyz = np.column_stack(((u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z))
        self.world = xyz @ pose[:3, :3].T + pose[:3, 3]

    def unsupported(self, current_pose_c2w, current_intrinsics=None):
        """Fraction of tiles with insufficient projected support, or None when no estimate exists."""
        if self.world is None or current_pose_c2w is None:
            return None
        pose = _array(current_pose_c2w).reshape(4, 4)
        k = self.anchor_k if current_intrinsics is None else _array(current_intrinsics).reshape(3, 3)
        if not np.isfinite(pose).all() or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
            return None
        # poses_c2w is a rigid camera-to-world transform.
        xyz = (self.world - pose[:3, 3]) @ pose[:3, :3]
        xyz = xyz[xyz[:, 2] > 1e-8]
        if not len(xyz):
            return 1.0
        u = (k[0, 0] * xyz[:, 0] / xyz[:, 2] + k[0, 2] - self.x0) / self.step
        v = (k[1, 1] * xyz[:, 1] / xyz[:, 2] + k[1, 2] - self.y0) / self.step
        h, w = self.grid_shape
        in_range = (u > -1) & (u < w) & (v > -1) & (v < h)
        u, v = u[in_range], v[in_range]
        ix, iy = np.floor(u).astype(np.intp), np.floor(v).astype(np.intp)
        supported = np.zeros((h, w), dtype=np.uint8)
        # Match A8's four-neighbor splat footprint at the sampled resolution.
        # Depth ordering does not affect binary occupancy among positive-confidence points.
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            x, y = ix + dx, iy + dy
            weight = (1 - np.abs(u - x)) * (1 - np.abs(v - y))
            keep = (weight > 0.02) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
            supported[y[keep], x[keep]] = 1
        size = (min(w, self.tile_cols), min(h, self.tile_rows))
        fractions = cv2.resize(supported.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        return float((fractions < self.min_tile_support).mean())
