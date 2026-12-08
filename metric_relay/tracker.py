"""A4: fresh metric depth at anchors; fixed 3D landmarks during 2D relay."""
from dataclasses import dataclass
import numpy as np
from .geometry import gray, corners, lk, berlof, pnp, sample_points, DepthProjector


class TrackingLost(RuntimeError):
    """A fresh depth cannot replace missing cross-frame correspondences."""


@dataclass
class Policy:
    anchor_age: int = 4
    min_track_ratio: float = .5
    min_coverage: float = 0.
    max_corners: int = 300
    max_depth: float = 200.
    motion_guided_lk: bool = False
    flow_method: str = 'lk'


def merge_tracks(old_previous, old_current, new_previous, new_current):
    """Keep old tracks first; append matches unique within one pixel at both ends."""
    previous = list(old_previous)
    current = list(old_current)
    for p, q in zip(new_previous, new_current):
        if previous and (np.any(np.linalg.norm(np.asarray(previous)-p, axis=1) <= 1.)
                         or np.any(np.linalg.norm(np.asarray(current)-q, axis=1) <= 1.)):
            continue
        previous.append(p)
        current.append(q)
    return (np.asarray(previous, np.float32).reshape(-1, 2),
            np.asarray(current, np.float32).reshape(-1, 2))


class MetricRelay:
    def __init__(self, provider, policy, matcher=None):
        self.provider = provider
        self.policy = policy
        if policy.flow_method not in ('lk', 'berlof', 'loma_b'):
            raise ValueError('flow_method must be lk, berlof or loma_b')
        self.matcher = matcher
        if policy.flow_method == 'loma_b' and matcher is None:
            raise ValueError('LoMa-B requires a shared matcher')
        self.prev_features = None
        self.anchor_id = -1
        self.prev_gray = None
        self.prev_pose = None
        self.older_pose = None
        self.prev_K = None
        self.depth_calls = 0

    def _track(self, current, K, uv, anchor_xyz=None):
        if self.matcher is not None:
            return self.matcher.track(self.prev_features, self.current_features, uv)
        initial = None
        if self.policy.motion_guided_lk and self.older_pose is not None:
            # Equal-step constant camera motion, using emitted C2W poses only.
            predicted_pose = self.prev_pose @ np.linalg.solve(self.older_pose, self.prev_pose)
            if anchor_xyz is None:
                xyz, keep = sample_points(self.prev_depth, self.prev_valid, uv, self.prev_K)
                source_pose = self.prev_pose
            else:
                xyz = anchor_xyz
                keep = np.ones(len(uv), bool)
                source_pose = self.anchor_pose
            T = np.linalg.solve(predicted_pose, source_pose)
            points = xyz @ T[:3, :3].T + T[:3, 3]
            pixels = points @ K.T
            with np.errstate(divide='ignore', invalid='ignore'):
                guess = pixels[:, :2] / pixels[:, 2:]
            h, w = current.shape
            good = (np.isfinite(guess).all(1) & (points[:, 2] > 1e-5)
                    & (guess[:, 0] > 1) & (guess[:, 0] < w-2)
                    & (guess[:, 1] > 1) & (guess[:, 1] < h-2))
            initial = uv.copy()
            initial[np.flatnonzero(keep)[good]] = guess[good]
        flow = berlof if self.policy.flow_method == 'berlof' else lk
        return flow(self.prev_gray, current, uv, initial=initial)

    def _depth(self, frame):
        depth, mask = self.provider.predict(frame)
        depth = np.asarray(depth, np.float32)
        valid = np.asarray(mask, bool) & np.isfinite(depth) & (depth > 1e-5) & (depth < self.policy.max_depth)
        if depth.shape != frame.rgb.shape[:2]:
            raise ValueError('Depth, tracking RGB and intrinsics must describe the same image geometry')
        self.depth_calls += 1
        return depth, valid

    def _anchor(self, frame, image, pose, depth, valid, index, uv=None):
        if uv is None:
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
        if self.matcher is not None:
            self.current_features = self.matcher.prepare(frame.rgb)
        if self.prev_gray is None:
            depth, valid = self._depth(frame)
            pose = np.eye(4)
            self._anchor(frame, current, pose, depth, valid, index)
            action, ratio, inliers, coverage = 'initial', 1., 0, float(valid.mean())
        else:
            due = index-self.anchor_id >= self.policy.anchor_age
            uv, ok = self._track(current, frame.K, self.last_uv, self.xyz[self.ids])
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
                # Reuse successful old LK matches; add up to max_corners new
                # candidates without replacing or truncating the surviving set.
                new_previous = corners(self.prev_gray, self.policy.max_corners)
                new_current, bridge_ok = self._track(current, frame.K, new_previous)
                previous_uv, current_uv = merge_tracks(
                    self.last_uv[ok], tracked_uv,
                    new_previous[bridge_ok], new_current[bridge_ok])
                previous_xyz, depth_ok = sample_points(
                    self.prev_depth, self.prev_valid, previous_uv, self.prev_K)
                # Locate CURRENT from PREVIOUS output depth, before predicting
                # new depth. New current depth is only used by subsequent frames.
                previous_to_current, inliers = pnp(
                    previous_xyz, current_uv[depth_ok], frame.K, current.shape, 42+index)
                if previous_to_current is None:
                    raise TrackingLost(f'frame {index}: previous-depth forward PnP failed ({len(previous_xyz)} matches; refresh={reason}); no fabricated pose')
                pose = self.prev_pose @ np.linalg.inv(previous_to_current)
                depth, valid = self._depth(frame)
                # Preserve the merged tracks across the depth refresh. Only
                # points without valid NEW depth are removed by _anchor.
                self._anchor(frame, current, pose, depth, valid, index, uv=current_uv)
                action = 'anchor_'+reason
                coverage = float(valid.mean())
            else:
                pose = self.anchor_pose @ np.linalg.inv(transform)
                self.ids, self.last_uv = ids, tracked_uv
                action = 'relay'
        if self.matcher is not None:
            self.prev_features = self.current_features
        self.prev_gray = current
        self.older_pose = None if self.prev_pose is None else self.prev_pose.copy()
        self.prev_pose = pose.copy()
        self.prev_K = frame.K.copy()
        self.prev_depth = depth.detach().cpu().numpy() if hasattr(depth, 'detach') else depth
        self.prev_valid = valid.detach().cpu().numpy() if hasattr(valid, 'detach') else valid
        return dict(pose=pose, depth=depth, valid=valid, K=frame.K,
                    action=action, anchor_id=self.anchor_id, track_ratio=ratio,
                    inliers=inliers, coverage=coverage, depth_calls=self.depth_calls,
                    height=current.shape[0], width=current.shape[1])
