"""A4: fresh metric depth at anchors; fixed 3D landmarks during 2D relay."""
from dataclasses import dataclass
import numpy as np
from .geometry import gray, corners, lk, pnp, sample_points, DepthProjector


class TrackingLost(RuntimeError):
    """A fresh depth cannot replace missing cross-frame correspondences."""


@dataclass
class Policy:
    anchor_age: int = 4
    min_track_ratio: float = .5
    min_coverage: float = 0.
    max_corners: int = 600
    max_depth: float = 200.


class MetricRelay:
    def __init__(self, provider, policy):
        self.provider = provider
        self.policy = policy
        self.anchor_id = -1
        self.prev_gray = None
        self.prev_pose = None
        self.prev_K = None
        self.depth_calls = 0

    def _depth(self, frame):
        depth, mask = self.provider.predict(frame)
        depth = np.asarray(depth, np.float32)
        valid = np.asarray(mask, bool) & np.isfinite(depth) & (depth > 1e-5) & (depth < self.policy.max_depth)
        if depth.shape != frame.rgb.shape[:2]:
            raise ValueError('Depth, tracking RGB and intrinsics must describe the same image geometry')
        self.depth_calls += 1
        return depth, valid

    def _anchor(self, frame, image, pose, depth, valid, index):
        uv = corners(image, self.policy.max_corners)
        xyz, keep = sample_points(depth, valid, uv, frame.K)
        self.xyz = xyz
        self.last_uv = uv[keep]
        self.ids = np.arange(len(xyz))
        self.initial_count = len(xyz)
        self.anchor_pose = pose.copy()
        self.anchor_id = index
        self.projector = DepthProjector(depth, valid, frame.K, self.provider.device)

    def step(self, rgb, K, index):
        frame = self.provider.prepare(rgb, K)
        current = gray(frame.rgb)
        if self.prev_gray is None:
            depth, valid = self._depth(frame)
            pose = np.eye(4)
            self._anchor(frame, current, pose, depth, valid, index)
            action, ratio, inliers, coverage = 'initial', 1., 0, float(valid.mean())
        else:
            due = index-self.anchor_id >= self.policy.anchor_age
            uv, ok = lk(self.prev_gray, current, self.last_uv)
            ids, tracked_uv = self.ids[ok], uv[ok]
            ratio = len(ids)/max(1, self.initial_count)
            transform, inliers = None, 0
            coverage = 0.
            reason = 'age' if due else 'low_match'
            if not due and ratio >= self.policy.min_track_ratio:
                transform, inliers = pnp(self.xyz[ids], tracked_uv, frame.K, current.shape, 42+index)
                reason = 'pnp_failure'
                if transform is not None:
                    depth, valid, coverage = self.projector.project(transform, frame.K, current.shape)
                    reason = 'low_coverage'
            refresh = due or ratio < self.policy.min_track_ratio or transform is None or coverage < self.policy.min_coverage
            if refresh:
                depth, valid = self._depth(frame)
                # New corners in the preceding image replenish the shrinking relay set.
                previous_uv = corners(self.prev_gray, self.policy.max_corners)
                current_uv, bridge_ok = lk(self.prev_gray, current, previous_uv)
                previous_uv, current_uv = previous_uv[bridge_ok], current_uv[bridge_ok]
                current_xyz, depth_ok = sample_points(depth, valid, current_uv, frame.K)
                # Source points now live in CURRENT camera coordinates. Target observations
                # live in PREVIOUS image coordinates: PnP returns current -> previous.
                current_to_previous, inliers = pnp(
                    current_xyz, previous_uv[depth_ok], self.prev_K, self.prev_gray.shape, 42+index)
                if current_to_previous is None:
                    raise TrackingLost(f'frame {index}: fresh-depth reverse PnP failed ({len(current_xyz)} matches); no fabricated pose')
                pose = self.prev_pose @ current_to_previous
                self._anchor(frame, current, pose, depth, valid, index)
                action = 'anchor_'+reason
                coverage = float(valid.mean())
            else:
                pose = self.anchor_pose @ np.linalg.inv(transform)
                self.ids, self.last_uv = ids, tracked_uv
                action = 'relay'
        self.prev_gray = current
        self.prev_pose = pose.copy()
        self.prev_K = frame.K.copy()
        return dict(pose=pose, depth=depth, valid=valid, K=frame.K,
                    action=action, anchor_id=self.anchor_id, track_ratio=ratio,
                    inliers=inliers, coverage=coverage, depth_calls=self.depth_calls,
                    height=current.shape[0], width=current.shape[1])
