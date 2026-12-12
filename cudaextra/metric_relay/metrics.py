"""Original full-sequence Sim(3) ATE and adjacent-frame RPE protocol."""
import numpy as np
from scipy.spatial.transform import Rotation


def score(pred, gt):
    p = np.array(pred, dtype=np.float64, copy=True)
    g = np.array(gt, dtype=np.float64, copy=True)
    if p.shape != g.shape or len(p) < 3 or not np.isfinite(p).all() or not np.isfinite(g).all():
        raise ValueError('Need at least three finite, matching poses')
    for a in (p, g):
        a[:, :3, :3] = Rotation.from_matrix(a[:, :3, :3]).as_matrix()
    x, y = p[:, :3, 3], g[:, :3, 3]
    mx, my = x.mean(0), y.mean(0)
    a, b = x-mx, y-my
    u, d, vt = np.linalg.svd(b.T @ a/len(x))
    signs = np.ones(3)
    if np.linalg.det(u @ vt) < 0:
        signs[-1] = -1
    R = (u*signs) @ vt
    variance = np.mean(np.sum(a*a, axis=1))
    if variance < 1e-15:
        raise ValueError('Degenerate predicted trajectory: Sim(3) alignment is undefined')
    scale = float(np.sum(d*signs)/variance)
    t = my-scale*R@mx
    p[:, :3, 3] = scale*x@R.T+t
    p[:, :3, :3] = R@p[:, :3, :3]
    absolute = np.linalg.norm(p[:, :3, 3]-g[:, :3, 3], axis=1)
    pred_rel = np.linalg.inv(p[:-1]) @ p[1:]
    gt_rel = np.linalg.inv(g[:-1]) @ g[1:]
    error = np.linalg.inv(gt_rel) @ pred_rel
    translation = np.linalg.norm(error[:, :3, 3], axis=1)
    rotation = np.rad2deg(Rotation.from_matrix(error[:, :3, :3]).magnitude())
    result = dict(ate_m=float(np.sqrt(np.mean(absolute**2))),
                  rpe_translation_m=float(np.sqrt(np.mean(translation**2))),
                  rpe_rotation_deg=float(np.sqrt(np.mean(rotation**2))),
                  alignment_scale=scale, frames=len(p))
    return result, p
