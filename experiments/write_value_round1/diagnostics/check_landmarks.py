"""CPU tracking-only reproducibility check on original Office RGB with real registered depth.
This isolates geometric anchor variants and does not run the neural writer.
"""
from pathlib import Path
from types import SimpleNamespace
import sys,json
import os
import numpy as np
import cv2
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'experiments/motion_writer_round1'),str(ROOT/'evaluation/lingbot2_target_speed'),str(ROOT/'baseline/lingbot-map-v2'),str(ROOT/'evaluation/lingbot2_vs_abot_20261130')]
from landmarks import install_landmark_capture, refine_anchor
from robust import estimate
from tracking import TrackingStream, grayscale, splat
from score import registered_depth
from lingbot_map2.utils.load_fn import cover_resize
from scipy.spatial.transform import Rotation

cv2.setNumThreads(1)
torch.set_num_threads(1)
OUT=ROOT/'outputs/write_value_round1/diagnostics'


def run(sequence,start,n,period,variant):
    m=json.loads((ROOT/'evaluation/lingbot2_vs_abot_20261130/data/7scenes'/sequence/'manifest.json').read_text())
    gt=np.load(m['gt'])[start:start+n]
    K=torch.tensor([[420.,0.,256.],[0.,420.,144.],[0.,0.,1.]])
    s=SimpleNamespace(output_device='cpu',rays=None,estimate=estimate);capture=variant=='carry'
    if capture:install_landmark_capture(s)
    logs=[];allposes=[];refresh_count=0;failures=0;initial=None
    for i,fn in enumerate(m['images'][start:start+n]):
        p=Path(fn)
        with Image.open(p) as im:
            rgb=cover_resize(np.asarray(im.convert('RGB'),np.float32),(512,288))
        frame=(torch.from_numpy(rgb).permute(2,0,1)[None,None]/255.)
        gray=grayscale(frame)
        if i==0 or i%24==0:
            d0=registered_depth(p.with_name(p.name.replace('.color.png','.depth.png'))).astype(np.float32)
            dep=cv2.resize(d0,(512,384),interpolation=cv2.INTER_NEAREST)[48:336]
            d=torch.from_numpy(dep.copy());support=d>0;d=torch.where(support,d,torch.ones_like(d))
            pose=gt[i].astype(np.float32)
            pred=dict(poses_c2w=torch.from_numpy(pose)[None],depth=d[None],depth_conf=support.float()[None],intrinsics=K[None],pose_enc=torch.zeros(1,9))
            TrackingStream.anchor_update(s,frame,pred);refresh_count+=1
        else:
            old=s.anchor;cv2.setRNGSeed(42)
            T=s.estimate(old['gray'],gray,old['corners'],old['xyz'],old['k'])
            if i==1:
                cv2.setRNGSeed(42);ref=estimate(old['gray'],gray,old['corners'],old['xyz'],old['k'])
                assert np.array_equal(T,ref)
            if T is None:
                failures+=1
                continue
            d,c,cover=splat(old['point'],old['conf'],old['K'],288,512,torch.from_numpy(T),old['depth'])
            if cover<.80:
                failures+=1;continue
            pose=old['c2w'] @ np.linalg.inv(T)
            pred=dict(poses_c2w=torch.from_numpy(pose)[None],depth=d[None],depth_conf=c[None],intrinsics=K[None],pose_enc=torch.zeros(1,9))
            if i%period==0:
                TrackingStream.anchor_update(s,frame,pred)
                if capture:
                    info=refine_anchor(s,old,pose,s.anchor['gray']); logs.append(info)
                    assert info['total']==len(s.anchor['corners'])==len(s.anchor['xyz'])
                    assert np.all(np.isfinite(s.anchor['xyz'])) and np.all(s.anchor['xyz'][:,2]>0)
        rerr=Rotation.from_matrix((pose[:3,:3].T @ gt[i,:3,:3]).astype(float)).magnitude()*180/np.pi
        perr=np.linalg.norm(pose[:3,3]-gt[i,:3,3])
        allposes.append([float(perr),float(rerr)])
    poses=np.asarray(allposes)
    return dict(scene=sequence,first=start,n=n,period=period,method=variant,fail=failures,
                gt_reset=refresh_count,coverage=len(poses),position_rmse_m=float(np.mean(poses[:,0]**2)**.5),rot_rmse_deg=float(np.mean(poses[:,1]**2)**.5),
                mean_carried=float(np.mean([q['carried'] for q in logs])) if logs else None,
                mean_new=float(np.mean([q['new_supported'] for q in logs])) if logs else None)

if __name__=='__main__':
    rows=[]
    for scene,first in [('office',510),('chess',225),('pumpkin',160),('redkitchen',280)]:
        for variant in ['default','carry']:
            r=run(scene,first,48,4,variant);rows.append(r);print(r,flush=True)
        # Persist incrementally in case host supervision interrupts other work.
        temp=OUT/'landmark_cpu.partial';temp.write_text(json.dumps(rows,indent=2));temp.replace(OUT/'landmark_cpu.json')
