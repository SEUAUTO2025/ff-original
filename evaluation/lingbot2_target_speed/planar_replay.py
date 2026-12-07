"""Replay the homography guard offline on saved poses and real consecutive RGB frames."""
import json

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from epi import relative_pose
from rotation_audit import DATA, OUT, rgb_gray, score


def replay(seq, split):
    folder=OUT/split/'robust.refresh'/seq
    manifest=json.loads((DATA/seq/'manifest.json').read_text())
    meta=json.loads((folder/'meta.json').read_text())
    ids=np.array(meta['raw_ids'])
    poses=np.load(folder/'poses.npy')
    K=np.array([[512.,0,256.],[0,512.,144.],[0,0,1.]])
    eligible=np.ones(len(ids),bool)
    if seq.startswith('7scenes'):
        with np.load(folder/'depth_samples.npz') as samples:
            K=np.median(samples['intrinsics'],axis=0).astype(float)
            medians=np.median(samples['depth'],axis=(1,2))
            z=np.interp(ids,samples['ids'],medians)
        eligible[1:]=np.linalg.norm(np.diff(poses[:,:3,3],axis=0),axis=1)>=.01*z[:-1]
    tracks={mode:[poses[0,:3,:3]] for mode in ('fast_direction','planar_guard')}
    accepted={mode:[] for mode in tracks}
    rejected=[]
    previous=rgb_gray(manifest['images'][ids[0]])
    for j,idx in enumerate(ids[1:],1):
        current=rgb_gray(manifest['images'][idx])
        for mode in tracks:
            guard=mode=='planar_guard'
            stats=dict(homography_tests=0,homography_rejections=0)
            delta=relative_pose(previous,current,K,fast=True,planar_guard=guard,stats=stats) if eligible[j] else None
            raw=Rotation.from_matrix(poses[j,:3,:3])
            if delta is not None:
                continuation=Rotation.from_matrix(tracks[mode][-1]@delta)
                raw=raw*Rotation.from_rotvec(.75*(raw.inv()*continuation).as_rotvec())
                accepted[mode].append(int(idx))
            if guard and stats['homography_rejections']:
                rejected.append(int(idx))
            tracks[mode].append(raw.as_matrix())
        previous=current
    truth=np.load(manifest['gt'])[ids,:3,:3]
    keys=np.asarray(meta['commit_ids'])
    phase=(ids[1:]-keys[0])%(keys[1]-keys[0])
    return {
        'raw_frame_ids':[int(ids[0]),int(ids[-1])],
        'pairs':len(ids)-1,
        'motion_gate_eligible':int(eligible[1:].sum()),
        'homography_rejected_raw_ids':rejected,
        'robust_rotation_rpe_deg':score(poses[:,:3,:3],truth,phase)['rpe_deg'],
        'modes':{mode:dict(accepted=len(accepted[mode]),accepted_raw_ids=accepted[mode],
                            rotation_rpe_deg=score(np.stack(tracks[mode]),truth,phase)['rpe_deg']) for mode in tracks}
    }


if __name__=='__main__':
    cv2.setNumThreads(2)
    cases=[('kitti/09','paired1'),('7scenes/office','paired1'),('kitti/10','heldout1'),('7scenes/stairs','heldout1')]
    results={seq:replay(seq,split) for seq,split in cases}
    output=dict(method='CPU replay using real RGB and saved robust.refresh poses. Homography RANSAC: 0.65px at width 256, 500 iterations, 0.99 confidence; reject support >= 0.75. Tests raw camera rotations only.',
                assumptions='KITTI uses nominal 512 px focal length and omits the unavailable baseline/depth prefilter. Indoor intrinsics use median recorded predictions. Median depths interpolated from sparse recorded indoor samples approximate the online gate. GT is used only for the final score.',
                clips=results)
    dest=OUT/'epipolar_planar_guard_cpu.json'
    dest.write_text(json.dumps(output,indent=2)+'\n')
    for seq,c in results.items():
        print(seq,[(name,v['accepted'],round(v['rotation_rpe_deg'],4)) for name,v in c['modes'].items()])
