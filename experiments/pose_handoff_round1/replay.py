"""Keep the committed map and native/matched geometric readouts independent, all references causal.

The native model pins camera centers globally; frame-to-frame geodesic displacement between the
same two images is separately observable from cheap neural-anchor depth + LK/PnP tracks. At
a genuine anchor, integrate that second measurement BEFORE correcting a fraction toward the newly
arrived neural pose. Ordinary poses still use the original reference-local 3D points.
"""
from pathlib import Path
import sys,json,csv
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/write_value_round1/handoff'
sys.path.insert(0,str(ROOT/'experiments/key4_refresh_value'))
from metrics import summarize_pose,teacher_scale
def mix(a,b,alpha):
    # relative Lie rotation and linear translation in the common reconstruction frame
    val=a.copy()
    val[:3,:3]=a[:3,:3]@Rotation.from_rotvec(Rotation.from_matrix(a[:3,:3].T@b[:3,:3]).as_rotvec()*alpha).as_matrix()
    val[:3,3]=(1-alpha)*a[:3,3]+alpha*b[:3,3]
    return val
def go(z,period,mode):
    poses=z['native_pose'];mp=z['match_pose'];ok=z['ok'];commits=z['commit'];N=len(poses)
    out=[poses[0]]; anchor=0;bridges=0;full=1
    for j in range(1,N):
        lag=j-anchor
        real=bool(commits[j] or lag>=period or not ok[j,lag])
        available=ok[j,lag]
        prior=out[anchor]@np.linalg.solve(poses[anchor],mp[j,lag]) if available else None
        if available and mode.startswith('ema'):
            prior=mp[j,lag]
        if real:
            full+=1
            if mode.startswith('bridge') and available:
                correction=float(mode.split('_')[1])
                pred=mix(prior,poses[j],correction)
                bridges+=1
            elif mode=='velocity' and len(out)>1:
                velocity=out[-1]@np.linalg.solve(out[-2],out[-1])
                pred=mix(velocity,poses[j],.5)
            else:pred=poses[j]
            anchor=j
        else:pred=prior
        if mode.startswith('ema'):pred=mix(out[-1],pred,float(mode.split('_')[1]))
        out.append(pred)
    return np.stack(out),bridges,full
def main():
    src=ROOT/'outputs';datasets=[('discovery',src/'key4_effect_v2/train_pairs'),('transfer',src/'key4_refresh_value/pairs'),('transfer',src/'key4_effect_v2/test_pairs')]
    rows=[]
    for label,folder in datasets:
        for f in sorted(folder.glob('*.npz')):
            with np.load(f) as z:
                data={k:z[k] for k in ('native_pose','gt_pose','match_pose','commit','ok','scene','dataset')}
            gt=data['gt_pose'];ref=data['native_pose'];scale=teacher_scale(ref,gt)
            for period in (4,6,8):
                for mode in ('stock','bridge_0.25','bridge_0.5','bridge_0.75','ema_0.5','ema_0.75','velocity'):
                    pred,bridges,n=go(data,period,mode);ee=summarize_pose(pred,gt,scale,native_poses=ref)
                    rows.append(dict(split=label,seq=f.stem,scene=str(data['scene']),dataset=str(data['dataset']),period=period,mode=mode,bridges=bridges,neural=n,frames=len(ref),**ee))
    with (OUT/'replay.csv').open('w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    summary=[]
    for label in ('discovery','transfer'):
        for p in (4,6,8):
            base={d['seq']:d for d in rows if d['period']==4 and d['mode']=='stock' and d['split']==label}
            for mode in ('stock','bridge_0.25','bridge_0.5','bridge_0.75','ema_0.5','ema_0.75','velocity'):
                sub=[d for d in rows if d['period']==p and d['mode']==mode and d['split']==label]
                rr={}
                for key in ('rpe_translation_m','rpe_rotation_deg','ate_local_sim3_m','ate_common_m','neural'):
                    r=np.array([d[key]/base[d['seq']][key] for d in sub])
                    rr[key]=dict(geomean_ratio=float(np.exp(np.log(r).mean())),median=float(np.median(r)),wins=int((r<1.-1e-7).sum()),n=len(r))
                summary.append(dict(split=label,period=p,mode=mode,summary=rr))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    for d in summary:
        if d['split']=='transfer':print(d['period'],d['mode'],[round(x['geomean_ratio'],3) for x in d['summary'].values()])
if __name__=='__main__':main()
