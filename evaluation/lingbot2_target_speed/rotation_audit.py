"""Offline rotation diagnostic on real RGB pairs and saved robust readout trajectories."""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from epi import relative_pose

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/lingbot2_target_speed'
DATA = ROOT/'evaluation/lingbot2_vs_abot_20261130/data'


def rgb_gray(path):
    im=cv2.imread(path)
    h,w=im.shape[:2]
    scale=max(288/h,512/w)
    nw,nh=round(scale*w),round(scale*h)
    im=cv2.resize(im,(nw,nh),interpolation=cv2.INTER_AREA)
    x,y=(nw-512)//2,(nh-288)//2
    return cv2.cvtColor(im[y:y+288,x:x+512],cv2.COLOR_BGR2GRAY)


def score(poses,truth,phase):
    delta=poses[:-1].transpose(0,2,1)@poses[1:]
    return score_relative(delta,truth,phase)


def score_relative(delta,truth,phase):
    gt=truth[:-1].transpose(0,2,1)@truth[1:]
    error=np.degrees((Rotation.from_matrix(gt).inv()*Rotation.from_matrix(delta)).magnitude())
    return dict(rpe_deg=float(np.sqrt(np.mean(error**2))),
                rpe_deg_by_phase=[float(np.sqrt(np.mean(error[phase==i]**2))) for i in range(phase.max()+1)])


def audit(seq):
    man=json.loads((DATA/seq/'manifest.json').read_text())
    d=OUT/'paired1/robust.refresh'/seq
    m=json.loads((d/'meta.json').read_text())
    ids=np.array(m['raw_ids'])
    ps=np.load(d/'poses.npy')[:,:3,:3]
    truth=np.load(man['gt'])[ids,:3,:3]
    keys=m['commit_ids']
    phase=(ids[1:]-keys[0])%(keys[1]-keys[0])
    # GPU runs use the predicted camera. This diagnostic deliberately takes only the image width.
    K=np.array([[512.,0.,256.],[0.,512.,144.],[0.,0.,1.]])
    prev=rgb_gray(man['images'][ids[0]])
    rotations=[]
    for idx in ids[1:]:
        gray=rgb_gray(man['images'][idx])
        rotations.append(relative_pose(prev,gray,K))
        prev=gray
    frac=sum(r is not None for r in rotations)/len(rotations)
    res=dict(pairs=len(rotations),fraction_passed_cheirality_gate=frac,raw=score(ps,truth,phase),
             fixed_focal_px=512.,gating='minimum positive-depth parallax support; no depth budget prefilter in replay')
    for alpha in (.5,.75):
        out=[ps[0]]
        for r,raw in zip(rotations,ps[1:]):
            anchor=Rotation.from_matrix(raw)
            if r is not None:
                propagated=Rotation.from_matrix(out[-1]@r)
                anchor=anchor*Rotation.from_rotvec(alpha*(anchor.inv()*propagated).as_rotvec())
            out.append(anchor.as_matrix())
        res['blend_'+str(alpha)]=score(np.stack(out),truth,phase)
    return res


if __name__=='__main__':
    cv2.setNumThreads(1)
    result={seq:audit(seq) for seq in ('kitti/09','7scenes/office')}
    p=OUT/'epipolar_rotation_offline.json'
    p.write_text(json.dumps(result,indent=2)+'\n')
    print(p)
    print(json.dumps(result,indent=2))
