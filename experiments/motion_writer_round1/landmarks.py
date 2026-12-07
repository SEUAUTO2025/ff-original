"""Carry an accepted LK observation and its known 3D point through a cheap write."""
import cv2
import numpy as np
import torch
from robust import estimate


def install_landmark_capture(stream):
    """Retain the existing robust estimator's PnP inliers without a second LK/PnP pass."""
    if getattr(stream, '_landmark_capture', False):
        return

    def track(old, current, corners, points, K):
        stream._landmark_measurement = None
        result = estimate(old, current, corners, points, K, return_inliers=True)
        if result is None:
            return None
        transform, indices, observations = result
        stream._landmark_measurement = (old, transform, indices, observations)
        return transform

    stream.estimate = track
    stream._landmark_measurement = None
    stream._landmark_capture = True


def _gather(anchor, pixels, height, width):
    """One transfer for sparse depth and support; handles CPU-only evaluation too."""
    if not len(pixels):
        return np.zeros((0, 2), dtype=np.float32)
    ij = np.rint(pixels).astype(np.intp)
    ij[:, 0] = np.clip(ij[:, 0], 0, width-1)
    ij[:, 1] = np.clip(ij[:, 1], 0, height-1)
    flat = ij[:, 1]*width + ij[:, 0]
    depth, confidence = anchor['depth'], anchor['conf']
    if torch.is_tensor(depth):
        ids = torch.as_tensor(flat, device=depth.device)
        values = torch.stack((depth.reshape(-1)[ids], confidence.reshape(-1)[ids]), dim=1)
        return values.detach().float().cpu().numpy()
    return np.stack((depth.reshape(-1)[flat], confidence.reshape(-1)[flat]), axis=1)


def _project(xyz, K):
    return xyz[:, :2] * (K.diagonal()[:2] / np.maximum(xyz[:, 2:3], 1e-8)) + K[:2, 2]


def _array(x):
    if torch.is_tensor(x):
        return x.detach().float().cpu().numpy()
    return np.asarray(x)


def refine_anchor(stream, old_anchor, current_pose, gray, *, carry_tracks=True):
    """Update matching landmarks after the standard RGB-D anchor update on a *matched* frame.

    Retained tracks keep their original 3D coordinates (expressed in the new
    camera), and use the measured LK correspondence as the new image position.
    New observations must have nonzero splat confidence at source and destination
    and be depth-consistent on projection into the previous image.
    """
    capture = stream._landmark_measurement
    if capture is None or capture[0] is not old_anchor['gray']:
        raise RuntimeError('refine_anchor expects the immediately preceding accepted match from this anchor')
    stream._landmark_measurement = None
    _, transform, indices, tracked_uv = capture
    cur = stream.anchor
    h, w = gray.shape
    expected_pose = old_anchor['c2w'] @ np.linalg.inv(transform)
    if not np.allclose(_array(current_pose).reshape(-1,4,4)[-1], expected_pose, rtol=2e-5, atol=2e-5):
        raise RuntimeError('capture does not match the supplied anchor pose')

    rotation, shift = transform[:3, :3], transform[:3, 3]
    tracked_xyz = old_anchor['xyz'][indices] @ rotation.T + shift
    if cur['corners'] is None:
        fresh_uv = np.empty((0, 2), np.float32)
        fresh_xyz = np.empty((0, 3), np.float32)
    else:
        fresh_uv = cur['corners'].reshape(-1, 2)
        fresh_xyz = cur['xyz']
    values = _gather(cur, np.concatenate((tracked_uv, fresh_uv)), h, w)
    track_d, track_conf = values[:len(tracked_uv)].T
    # PnP has accepted these matches. A tracked point may safely cross an
    # unfilled splat pixel, but a supported, inconsistent surface rejects it.
    keep = ((tracked_xyz[:, 2] > 1e-5) &
            (np.linalg.norm(_project(tracked_xyz, cur['k'])-tracked_uv, axis=1) < 3.0) &
            ((track_conf<=0) | (np.abs(track_d-tracked_xyz[:,2]) <= .08*track_d)))
    if not carry_tracks:
        keep[:] = False
    track_uv, track_xyz = tracked_uv[keep], tracked_xyz[keep]
    fresh_values = values[len(tracked_uv):]
    in_old = (fresh_xyz-shift) @ rotation
    old_uv = _project(in_old, old_anchor['k'])
    inside = (np.isfinite(old_uv).all(axis=1) & (in_old[:,2] > 1e-5) &
              (old_uv[:,0]>=0) & (old_uv[:,0]<w) & (old_uv[:,1]>=0) & (old_uv[:,1]<h))
    support = np.zeros(len(fresh_uv), bool)
    candidates = inside & (fresh_values[:,1] > 0)
    source_d, source_conf = _gather(old_anchor, old_uv[candidates], h, w).T
    support[candidates] = (source_conf > 0) & (np.abs(source_d-in_old[candidates,2]) <= .08*source_d)

    occupancy = np.zeros((h,w), dtype=np.uint8)
    if len(track_uv):
        ii = np.rint(track_uv).astype(int)
        occupancy[ii[:,1],ii[:,0]]=1
        occupancy = cv2.dilate(occupancy, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))
    jj = np.rint(fresh_uv).astype(int)
    support &= ~occupancy[jj[:,1],jj[:,0]].astype(bool)
    room = max(0, 600 - len(track_uv))
    new_ids = np.flatnonzero(support)[:room]
    cur['corners'] = np.ascontiguousarray(np.concatenate((track_uv, fresh_uv[new_ids])), dtype=np.float32).reshape(-1,1,2)
    cur['xyz'] = np.ascontiguousarray(np.concatenate((track_xyz, fresh_xyz[new_ids])), dtype=np.float32)
    return dict(inliers=len(indices),carried=len(track_uv),new_supported=len(new_ids),total=len(cur['xyz']))
