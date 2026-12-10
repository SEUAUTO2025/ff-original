"""A4: fresh metric depth at anchors; fixed 3D landmarks during 2D relay."""
from dataclasses import dataclass
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor
from .geometry import gray, corners, lk, pnp, sample_points, DepthProjector


class TrackingLost(RuntimeError):
    """Tracking cannot continue after a terminal pose estimation failure."""


@dataclass
class Policy:
    anchor_age: int = 4
    min_track_ratio: float = .5
    min_coverage: float = 0.
    max_corners: int = 300
    max_depth: float = 200.
    parallel_refresh: bool = False
    tracking_backend: str = "cpu"
    refresh_pose: str = "vggt_mu"


class MetricRelay:
    def __init__(self, provider, policy, fallback):
        self.provider = provider
        self.policy = policy
        self.fallback = fallback
        self.cuda_tracking = None
        if policy.tracking_backend in ("cuda", "cuda_aligned"):
            from .cuda_tracking import CudaTracking
            self.cuda_tracking = CudaTracking(
                policy.max_corners, provider.device, aligned=policy.tracking_backend == "cuda_aligned")
        elif policy.tracking_backend != "cpu":
            raise ValueError("Unknown tracking backend: " + policy.tracking_backend)
        if policy.refresh_pose not in ('vggt_mu', 'reposed_age'):
            raise ValueError('Unknown refresh pose policy: ' + policy.refresh_pose)
        self.reposed_attempts = 0
        self.reposed_calls = 0
        self.pose_model_calls = 0
        self.anchor_id = -1
        self.prev_gray = None
        self.prev_pose = None
        self.prev_K = None
        self.depth_calls = 0
        self.pixel_grid = None
        self.executor = None
        if policy.parallel_refresh:
            self.executor = ThreadPoolExecutor(max_workers=2)
            self.streams = [torch.cuda.Stream(device=provider.device) for _ in range(2)]

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(wait=True)
            self.executor = None

    def _on_stream(self, stream, fn, *args):
        with torch.cuda.device(self.provider.device), torch.cuda.stream(stream):
            result = fn(*args)
            stream.synchronize()
            return result

    def _refresh_predictions(self, frame, rgb, K):
        args = (self.prev_rgb, rgb, self.prev_input_K, K)
        if self.executor is None:
            return self._depth(frame), self.fallback.predict(*args)
        for stream in self.streams:
            stream.wait_stream(torch.cuda.current_stream(self.provider.device))
        depth = self.executor.submit(self._on_stream, self.streams[0], self._depth, frame)
        pose = self.executor.submit(self._on_stream, self.streams[1], self.fallback.predict, *args)
        try:
            return depth.result(), pose.result()
        finally:
            # Do not let failed-frame work overlap the next frame or sequence.
            for future in (depth, pose):
                if not future.done():
                    future.exception()


    def _depth(self, frame):
        depth, mask = self.provider.predict(frame)
        depth = torch.as_tensor(depth, device=self.provider.device, dtype=torch.float32)
        valid = torch.as_tensor(mask, device=depth.device, dtype=torch.bool)
        valid = valid & torch.isfinite(depth) & (depth > 1e-5) & (depth < self.policy.max_depth)
        if depth.shape != frame.rgb.shape[:2]:
            raise ValueError('Depth, tracking RGB and intrinsics must describe the same image geometry')
        self.depth_calls += 1
        return depth, valid

    def _anchor(self, frame, image, pose, depth, valid, index):
        uv = self.cuda_tracking.corners() if self.cuda_tracking is not None else corners(image, self.policy.max_corners)
        xyz, keep = sample_points(depth, valid, uv, frame.K)
        self.xyz = xyz
        self.last_uv = uv[keep]
        self.ids = np.arange(len(xyz))
        if self.policy.refresh_pose == 'reposed_age':
            self.anchor_uv = self.last_uv
            self.anchor_K = frame.K.copy()
        self.initial_count = len(xyz)
        self.anchor_pose = pose.copy()
        self.anchor_id = index
        self.projector = DepthProjector(depth, valid, frame.K, self.provider.device, self.pixel_grid)
        self.pixel_grid = self.projector.pixel_grid

    def step(self, rgb, K, index):
        if self.provider.config.get('optimisation', {}).get('compile', False) or getattr(self.fallback, 'optimisation', {}).get('compile', False):
            torch.compiler.cudagraph_mark_step_begin()
        frame = self.provider.prepare(rgb, K)
        current = gray(frame.rgb)
        if self.cuda_tracking is not None:
            self.cuda_tracking.set_frame(current)
        pose_source = 'pnp'
        if self.prev_gray is None:
            pose_source = 'initial'
            depth, valid = self._depth(frame)
            pose = np.eye(4)
            self._anchor(frame, current, pose, depth, valid, index)
            action, ratio, inliers, coverage = 'initial', 1., 0, float(valid.float().mean())
        else:
            due = index-self.anchor_id >= self.policy.anchor_age
            uv, ok = self.cuda_tracking.lk(self.last_uv) if self.cuda_tracking is not None else lk(self.prev_gray, current, self.last_uv)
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
                action = 'refresh_'+reason
                inliers = 0
                use_reposed = (self.policy.refresh_pose == 'reposed_age' and due
                               and ratio >= self.policy.min_track_ratio)
                pose_source = 'vggt_mu'
                if use_reposed:
                    from .reposed import estimate
                    depth, valid = self._depth(frame)
                    self.reposed_attempts += 1
                    transform, inliers = estimate(
                        self.anchor_uv[ids], self.xyz[ids], tracked_uv, depth, valid,
                        self.anchor_K, frame.K, 42 + index)
                    if transform is not None:
                        pose = self.anchor_pose @ np.linalg.inv(transform)
                        self.reposed_calls += 1
                        pose_source = 'reposed'
                    else:
                        inliers = 0
                        current_to_previous = self.fallback.predict(
                            self.prev_rgb, rgb, self.prev_input_K, K)
                else:
                    (depth, valid), current_to_previous = self._refresh_predictions(frame, rgb, K)
                if pose_source == 'vggt_mu':
                    pose = self.prev_pose @ current_to_previous
                    self.pose_model_calls += 1
                # Start a new set of current-frame corners after every refresh.
                self._anchor(frame, current, pose, depth, valid, index)
                coverage = float(valid.float().mean())
            else:
                pose = self.anchor_pose @ np.linalg.inv(transform)
                self.ids, self.last_uv = ids, tracked_uv
                action = 'relay'
        self.prev_rgb = rgb.copy()
        self.prev_input_K = np.array(K, copy=True)
        self.prev_gray = current
        self.prev_pose = pose.copy()
        self.prev_K = frame.K.copy()
        return dict(pose=pose, depth=depth, valid=valid, K=frame.K,
                    action=action, anchor_id=self.anchor_id, track_ratio=ratio,
                    inliers=inliers, coverage=coverage, depth_calls=self.depth_calls,
                    pose_source=pose_source, pose_model_calls=self.pose_model_calls,
                    height=current.shape[0], width=current.shape[1])
