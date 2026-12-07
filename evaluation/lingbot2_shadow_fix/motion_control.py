"""Causal pose-only baselines reading only the scheduled native commit poses."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'evaluation/lingbot2_vs_abot_20261130'
sys.path.insert(0,str(BASE))
from score import pose_score


def causal_pose_baseline(raw, ids):
    out=raw[ids[0]].copy()[None].repeat(len(raw),axis=0)
    hold=out.copy()
    for j,anchor in enumerate(ids):
        end=ids[j+1] if j+1<len(ids) else len(raw)
        hold[anchor:end]=raw[anchor]
        out[anchor]=raw[anchor]
        if end<=anchor+1:
            continue
        previous=ids[j-1]
        ratio=np.arange(1,end-anchor)/(anchor-previous)
        out[anchor+1:end,:3,3]=raw[anchor,:3,3]+ratio[:,None]*(raw[anchor,:3,3]-raw[previous,:3,3])
        R=Rotation.from_matrix(raw[anchor,:3,:3])
        omega=(Rotation.from_matrix(raw[previous,:3,:3]).inv()*R).as_rotvec()
        out[anchor+1:end,:3,:3]=(R*Rotation.from_rotvec(ratio[:,None]*omega)).as_matrix()
    return hold,out


def main():
    dest=ROOT/'outputs/lingbot2_shadow_fix'
    rows=[]
    for path in sorted((BASE/'results').glob('*/*/lingbot2/metrics.json')):
        folder=path.parent
        scene=folder.parent.name
        ds=folder.parent.parent.name
        meta=json.loads((folder/'inference.json').read_text())
        ids=np.array(meta['native']['persistent_raw_ids'])
        orig=json.loads(path.read_text())['pose']
        raw=np.load(folder/'poses_raw.npy')
        gt=np.load(folder/'poses_gt.npy')
        assert ids[0]==0 and ids[-1]<len(raw) and len(raw)==len(gt)
        hold,cv=causal_pose_baseline(raw,ids)
        for name,metrics in [('native',orig),('hold',pose_score(hold,gt)[0]),('velocity',pose_score(cv,gt)[0])]:
            rows.append(dict(dataset=ds,scene=scene,method=name,frames=len(raw),commits=len(ids),**metrics))
    with (dest/'motion_control.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for ds in ['kitti','7scenes','vbr']:
        for name in ['native','hold','velocity']:
            subset=[r for r in rows if r['dataset']==ds and r['method']==name]
            print(ds,name,len(subset),[round(np.mean([r[k] for r in subset]),4)
                  for k in ('ate_m','rpe_translation_m','rpe_rotation_deg')],flush=True)


if __name__=='__main__':
    main()
