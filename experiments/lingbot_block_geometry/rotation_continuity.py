"""Post-hoc temporal decomposition of block-ablation orientation error; no tuning or GPU."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/lingbot_block_geometry'
def deg_angle(rot):return np.degrees(rot.magnitude())
def rms(a):return float(np.sqrt(np.mean(np.square(a))))
def study():
    rows=[]
    for m in sorted((OUT/'runs/clips/native').glob('*/*/meta.json')):
        info=json.loads(m.read_text()); seq=info['sequence']
        ids=np.array(info['raw_ids']); key=np.isin(ids,info['commit_ids'])
        with np.load(m.parent/'anchors.npz') as z:previous=int(z['ids'][-1])
        intervals=[]
        for i,commit in zip(ids,key):
            if commit:previous=int(i)
            intervals.append(previous)
        intervals=np.array(intervals)
        native=Rotation.from_matrix(np.load(m.parent/'poses.npy')[:,:3,:3])
        for b in (9,10,23,24,37,38):
            run=OUT/'runs/clips'/f'b{b:02d}'/seq
            if not (run/'meta.json').exists():continue
            actual=Rotation.from_matrix(np.load(run/'poses.npy')[:,:3,:3])
            # Left errors are all in the single stream's fixed world coordinate frame.
            E=actual*native.inv()
            angle=deg_angle(E)
            right=np.where(~key[1:]&~key[:-1])[0]+1
            ref=intervals[right]
            l=right-1
            p=deg_angle(E[l].inv()*E[right])
            # SO(3) geodesic: change in E equals the induced error in adjacent relative rotation.
            pert=(actual[l].inv()*actual[right])*(native[l].inv()*native[right]).inv()
            if not np.allclose(p,deg_angle(pert),atol=3e-5):raise AssertionError('SO(3) decomposition')
            vec=E.as_rotvec()
            valid=(angle[l]>1e-6)&(angle[right]>1e-6)
            cos=(vec[l[valid]]*vec[right[valid]]).sum(1)/(np.linalg.norm(vec[l[valid]],axis=1)*np.linalg.norm(vec[right[valid]],axis=1))
            true_s=0.;shuf_s=0.;n=0
            for age in np.unique(ids[right]-ref):
                take=right[ids[right]-ref==age]
                if len(take)<2:continue
                # Each observed right endpoint occurs exactly once per permutation and its age is unchanged.
                true_s+=sum(deg_angle(E[take-1].inv()*E[take])**2)
                for k in range(1,len(take)):
                    shuf_s+=sum(deg_angle(E[take-1].inv()*E[np.roll(take,k)])**2)/(len(take)-1)
                n+=len(take)
            boundary=np.where(key[1:]^key[:-1])[0]+1
            edge=deg_angle(E[boundary-1].inv()*E[boundary])
            rows.append(dict(group=info['group'],scene=seq,block=b,ordinary_pairs=len(p),
                key_intervals=len(set(ref)), boundary_pairs=len(edge),shuffle_eligible_pairs=n,
                ordinary_endpoint_rms_deg=rms(np.r_[angle[l],angle[right]]),ordinary_pair_rms_deg=rms(p),
                boundary_pair_rms_deg=rms(edge),ordinary_direction_median_cos=float(np.median(cos)),
                natural_eligible_rms_deg=(true_s/n)**.5 if n else np.nan,
                shuffled_other_interval_same_age_rms_deg=(shuf_s/n)**.5 if n else np.nan,
                natural_over_shuffled_rms=(true_s/shuf_s)**.5 if shuf_s else np.nan))
    if rows:
        target=OUT/'rotation_continuity.csv'
        with target.with_suffix('.tmp').open('w') as f:
            w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
        target.with_suffix('.tmp').replace(target)
    for b in (9,10,23,24,37,38):
        r=[x for x in rows if x['block']==b]
        if r:print(b,len(r),np.round(np.nanmedian([[x[k] for k in ('ordinary_direction_median_cos','ordinary_endpoint_rms_deg','ordinary_pair_rms_deg','boundary_pair_rms_deg','natural_over_shuffled_rms')] for x in r],axis=0),3))
if __name__=='__main__':study()
