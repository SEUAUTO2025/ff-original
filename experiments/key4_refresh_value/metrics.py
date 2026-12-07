"""Paired refresh-schedule scoring in the unchanged native pose gauge.

The windows start from the same native history. The native teacher's Sim(3)
is fit once per clip and then applied unchanged to every policy. These local
numbers are not full-sequence benchmarks. Ground truth belongs to the scorer
or an explicitly noncausal diagnostic oracle, not a live policy.
"""
import numpy as np


def _rotation(p):
    p = np.asarray(p, dtype=np.float64)
    r = p[..., :3, :3]
    # Match the released comparison's orthogonalization of network rotations.
    u, _, vh = np.linalg.svd(r)
    correction = np.where(np.linalg.det(u @ vh) < 0, -1., 1.)
    u[..., :, -1] *= correction[..., None]
    return u @ vh


def rotation_rpe_deg(prev_pred, cur_pred, prev_gt, cur_gt):
    """Angle between adjacent local rotations (degrees); vectorized."""
    rp = np.swapaxes(_rotation(prev_pred), -1, -2) @ _rotation(cur_pred)
    rg = np.swapaxes(_rotation(prev_gt), -1, -2) @ _rotation(cur_gt)
    r = np.swapaxes(rg, -1, -2) @ rp
    skew = np.stack((r[...,2,1]-r[...,1,2],r[...,0,2]-r[...,2,0],r[...,1,0]-r[...,0,1]),axis=-1)
    return np.rad2deg(np.arctan2(np.linalg.norm(skew,axis=-1), np.trace(r,axis1=-2,axis2=-1)-1))


def translation_rpe_m(prev_pred, cur_pred, prev_gt, cur_gt, scale):
    """Magnitude of translation of inv(G_rel) @ P_rel in GT metres.

    Global alignment rotation cancels from local relative translations.
    """
    def local(a,b):
        a,b = np.asarray(a),np.asarray(b)
        dt = b[..., :3,3] - a[..., :3,3]
        return (np.swapaxes(_rotation(a), -1, -2) @ dt[...,None])[...,0]
    return np.linalg.norm(float(scale)*local(prev_pred,cur_pred)-local(prev_gt,cur_gt),axis=-1)


def _alignment(ref,gt):
    p = np.asarray(ref,dtype=np.float64); g = np.asarray(gt,dtype=np.float64)
    keep = np.isfinite(g).all(axis=(-1,-2))
    if p.shape != g.shape or not np.isfinite(p).all() or keep.sum() < 3:
        raise ValueError('Need at least three matching finite GT poses and finite predictions')
    x = p[keep,:3,3]; y = g[keep,:3,3]
    mx,my=x.mean(0),y.mean(0)
    a,b=x-mx,y-my
    u,d,vt=np.linalg.svd(b.T@a / len(x))
    sign=np.ones(3)
    if np.linalg.det(u@vt)<0: sign[-1]=-1.
    rot=(u*sign)@vt
    var=np.mean(np.sum(a*a,axis=1))
    if var<1e-15: raise ValueError('Clip too static to establish metric scale')
    scale=float(np.sum(d*sign)/var)
    if not np.isfinite(scale) or scale <= 0: raise ValueError('Nonpositive trajectory scale')
    return scale,rot,my-scale*rot@mx


def teacher_scale(native_poses,gt_poses):
    return _alignment(native_poses,gt_poses)[0]


def summarize_pose(pred,gt,common_scale,*,native_poses=None):
    """Use native Sim(3) for ATE and native scale for translation RPE.

    ate_local_sim3_m refits each policy and is labelled separately.
    If native poses are absent, common ATE is omitted (scale alone cannot fix gauge).
    """
    p=np.asarray(pred,dtype=np.float64); g=np.asarray(gt,dtype=np.float64)
    if not np.isfinite(p).all(): raise ValueError('Missing predicted poses')
    keep=np.isfinite(g).all(axis=(-1,-2))
    pair=keep[:-1]&keep[1:]
    if not pair.any(): raise ValueError('No valid consecutive GT')
    def ate(al):
        s,r,t=al
        return float(np.sqrt(np.mean(np.sum((s*p[keep,:3,3]@r.T+t-g[keep,:3,3])**2,axis=1))))
    a,b,c,d=(p[:-1][pair],p[1:][pair],g[:-1][pair],g[1:][pair])
    tr=translation_rpe_m(a,b,c,d,common_scale); rr=rotation_rpe_deg(a,b,c,d)
    out=dict(ate_local_sim3_m=ate(_alignment(p,g)), rpe_translation_m=float(np.sqrt(np.mean(tr**2))),
             rpe_rotation_deg=float(np.sqrt(np.mean(rr**2))), native_scale=float(common_scale),
             n_poses=int(keep.sum()),n_pairs=int(pair.sum()))
    if native_poses is not None:
        al=_alignment(native_poses,g)
        if not np.isclose(al[0],common_scale, rtol=1e-6): raise ValueError('Inconsistent common alignment')
        out['ate_common_m']=ate(al)
    return out


def depth_absrel_percent(prediction,target,mask=None):
    """Dense depth (incl. hole fills), no independent scale fit or support masking."""
    pred=np.asarray(prediction,dtype=np.float64); target=np.asarray(target,dtype=np.float64)
    if pred.shape!=target.shape: raise ValueError((pred.shape,target.shape))
    good=np.isfinite(target)&(target>1e-6)
    if mask is not None: good &= np.asarray(mask,dtype=bool)
    if not good.any() or not np.isfinite(pred[good]).all():
        raise ValueError('Missing valid target or predicted depths')
    return float(100*np.mean(np.abs(pred[good]-target[good])/target[good]))


def audit_fixed_route(table, archive_dir):
    """Independent parity check vs saved frames of the real full-sequence fixed Key4 run."""
    from pathlib import Path
    archive_dir=Path(archive_dir)
    with np.load(table) as d:
        ids=d['ids'];ok=d['ok'];mp=d['match_pose'];native=d['native_pose'];commit=d['commit'];regular=d['regular']
    if not regular[0] or np.any(np.diff(ids)!=1):
        raise ValueError('Need an actual shared refresh at start of a contiguous table')
    with np.load(archive_dir/'routing.npz') as route:
        np.testing.assert_array_equal(route['committed'][ids],commit)
        np.testing.assert_array_equal(route['scheduled_refresh'][ids],regular)
        saved_track=route['tracked'][ids];saved_fallback=route['fallback'][ids]
        saved_anchor=route['anchor_ids'][ids]
    pred=native.copy(); anchor=0
    track=np.zeros(len(ids),bool);fail=track.copy(); ar=np.full(len(ids),-1)
    for j in range(1,len(ids)):
        age=j-anchor; ar[j]=ids[anchor]
        if regular[j]:
            anchor=j
        elif commit[j]:
            continue
        elif age>=ok.shape[1]:
            raise ValueError('Fixed gap not covered')
        elif ok[j,age]:
            pred[j]=mp[j,age];track[j]=True
        else:
            anchor=j;fail[j]=True
    saved=np.load(archive_dir/'poses_raw.npy',mmap_mode='r')[ids]
    diff=np.max(abs(saved-pred),axis=(-1,-2))
    return dict(frames=len(ids),track_mismatches=int(np.count_nonzero(track!=saved_track)),
                fallback_mismatches=int(np.count_nonzero(fail!=saved_fallback)),
                anchor_mismatches=int(np.count_nonzero(ar[1:]!=saved_anchor[1:])),
                abs_pose_diff_max=float(diff.max()),abs_pose_diff_median=float(np.median(diff)),
                n_pose_diff_gt_1e4=int((diff>1e-4).sum()))
