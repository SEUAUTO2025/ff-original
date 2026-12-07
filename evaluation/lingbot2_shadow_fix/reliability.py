"""Compare causal curvature-dependent readout correction with true keyframe shadow probes."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from analyze import ROOT, pose_score


def score_scene(seq, w, mode):
    base=ROOT/'outputs/lingbot2_shadow_fix'/seq
    probe=np.load(base/'shadow.npz')
    m=json.loads((ROOT/'evaluation/lingbot2_vs_abot_20261130/data'/seq/'manifest.json').read_text())
    gt=np.load(m['gt'])
    poses=np.load(ROOT/'outputs/lingbot2_commit_read'/seq/'B/poses_raw.npy').astype('float64')
    ids=probe['ids']
    if mode=='raw':
        return pose_score(poses,gt)[0]
    result=poses.copy()
    entries=[]
    for j in range(24,len(ids)):
        k=ids[j]
        end=ids[j+1] if j+1<len(ids) else len(poses)
        if end-k<=1 or k-ids[j-1]<3:
            continue
        rr=Rotation.from_matrix(poses[[k-2,k-1,k+1,k],:3,:3])
        a,b,c,x=rr
        halfway=(c*b.inv()).as_rotvec()*.5
        midpoint=Rotation.from_rotvec(halfway)*b
        rot_signal=(x*midpoint.inv()).as_rotvec()
        rot_noise=halfway-(b*a.inv()).as_rotvec()
        p0,p1,p2,anchor=poses[[k-2,k-1,k+1,k],:3,3]
        center=(p1+p2)*.5
        trans_signal=anchor-center
        trans_noise=.5*(p2-p1)-(p1-p0)
        if mode in ('kinematic','quadratic'):
            # On a quadratic trajectory v_sec-v_left=1.5*a, and midpoint
            # interpolation overshoots by a/2. Use the same tangent relation for SO(3).
            if mode=='quadratic':
                center=center-trans_noise/3.
                midpoint=Rotation.from_rotvec(-rot_noise/3.)*midpoint
                trans_signal=anchor-center
                rot_signal=(x*midpoint.inv()).as_rotvec()

        def shrink(signal,noise):
            s=np.dot(signal,signal)
            n=np.dot(noise,noise)
            if mode in ('full','quadratic'):
                return 1.
            if mode=='fixed':
                return w
            if mode=='kinematic':
                return s/(s+n/9.+1.e-30)
            if mode=='soft':
                return s/(s+w*w*n+1e-30)
            if mode=='hard':
                return float(s>w*w*n)
            raise ValueError(mode)
        # Fraction of correction about the virtual keyframe (local pivot).
        tw=shrink(trans_signal,trans_noise)
        rw=shrink(rot_signal,rot_noise)
        R=Rotation.from_rotvec(rw*rot_signal)
        result[k+1:end,:3,3]=(R.apply(poses[k+1:end,:3,3]-center)
                               +center+tw*trans_signal)
        result[k+1:end,:3,:3]=(R*Rotation.from_matrix(poses[k+1:end,:3,:3])).as_matrix()
        true_r=(x*Rotation.from_matrix(probe['sparse'][j,:3,:3]).inv()).as_rotvec()
        true_t=anchor-probe['sparse'][j,:3,3]
        entries.append((tw,rw,np.linalg.norm(tw*trans_signal-true_t),np.linalg.norm(rw*rot_signal-true_r),
                        np.linalg.norm(trans_signal-true_t),np.linalg.norm(rot_signal-true_r)))
    m=pose_score(result,gt)[0]
    vals=np.array(entries)
    m.update(translation_gain=float(vals[:,0].mean()),rotation_gain=float(vals[:,1].mean()),
             shadow_translation_rmse_ratio=float((np.mean(vals[:,2]**2)/np.mean(vals[:,4]**2))**.5),
             shadow_rotation_rmse_ratio=float((np.mean(vals[:,3]**2)/np.mean(vals[:,5]**2))**.5),
             eligible=int(len(entries)))
    return m


if __name__=='__main__':
    reports={}
    for seq in ('kitti/09','7scenes/office'):
        reports[seq]={}
        for mode, weights in [('full',[1]),('kinematic',[1]),('quadratic',[1]),('fixed',[.5]),('hard',[.5,1.,2.]),('soft',[.5,1.,2.])]:
            for w in weights:
                m=score_scene(seq,w,mode)
                reports[seq][f'{mode}_{w}']=m
                print(seq,mode,w, *(round(m[k],5) for k in ['ate_m','rpe_translation_m','rpe_rotation_deg','shadow_translation_rmse_ratio','shadow_rotation_rmse_ratio','translation_gain','rotation_gain']))
    folds={}
    for train,test in [('kitti/09','7scenes/office'),('7scenes/office','kitti/09')]:
        candidates=[n for n in reports[train] if n.startswith(('soft','hard','fixed','full'))]
        def teacher_cost(scene, name):
            value=reports[scene][name]
            return (value['shadow_translation_rmse_ratio']*value['shadow_rotation_rmse_ratio'])**.5
        chosen=min(candidates,key=lambda name:teacher_cost(train,name))
        folds[train]=dict(test_scene=test,chosen=chosen,selection='geometric mean of shadow-relative translation and rotation RMS ratios',
                          test_cost=teacher_cost(test,chosen),kinematic_test_cost=teacher_cost(test,'kinematic_1'))
    (ROOT/'outputs/lingbot2_shadow_fix/reliability_folds.json').write_text(json.dumps(folds,indent=2)+'\n')
    (ROOT/'outputs/lingbot2_shadow_fix/reliability.json').write_text(json.dumps(reports,indent=2)+'\n')
