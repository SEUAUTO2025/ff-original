"""Audit whether key8-new rays were already observable between scheduled keyframes."""
import json
from pathlib import Path
import numpy as np
from geometry_labels import visibility
from geometry_select import OUT as GEOMETRY, open_sequence


def audit(scene,start):
    source=GEOMETRY/f'{scene}_{start}.npz'
    seq=open_sequence('7scenes/'+scene)
    counts=[]; angles=[]; uncertain=[]
    with np.load(source) as g:
        ref=[]
        for i,absolute in enumerate(g['ids']):
            if g['key'][i]:
                ref=[]
                continue
            sample=g['mask'][i]==2
            depth=g['depth'][i][sample]
            uv=np.stack([g['x'][sample],g['y'][sample],np.ones(len(depth))],axis=-1)
            cam=uv@np.linalg.inv(g['K'][i]).T*depth[:,None]
            pose=g['c2w'][i]; world=cam@pose[:3,:3].T+pose[:3,3]
            seen_counts=np.zeros(len(depth),int); max_angle=np.zeros(len(depth)); any_unknown=np.zeros(len(depth),bool)
            for past in ref:
                seen,off,occ=visibility(cam,np.ones(len(depth),bool),past.K,np.linalg.inv(past.c2w)@pose,past.depth)
                seen_counts+=seen;any_unknown |= ~(seen|off|occ)
                a=world-pose[:3,3];b=world-past.c2w[:3,3]
                angle=np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b),axis=-1),np.sum(a*b,axis=-1)))
                max_angle=np.maximum(max_angle,np.where(seen,angle,0))
            counts.append(seen_counts);angles.append(max_angle);uncertain.append(any_unknown)
            ref.append(seq.frame(int(absolute)))
    n=np.concatenate(counts); ang=np.concatenate(angles); un=np.concatenate(uncertain)
    at_least_one=n>0
    return dict(scene=scene,start=start,scored_new_rays=len(n),seen_in_recent_ordinary=int(at_least_one.sum()),seen_in_two_or_more=int((n>=2).sum()),
                all_recent_definitely_unseen=int(((n==0)&~un).sum()),unclear=int(((n==0)&un).sum()),
                median_max_parallax_on_confirmed_deg=float(np.median(ang[at_least_one])),
                at_least_angle_among_all={str(t):int((at_least_one&(ang>=t)).sum()) for t in [.5,1,2,3]},
                seen_recent_pct=100*at_least_one.mean())


def main():
    out=GEOMETRY.parent/'visibility_intervention';out.mkdir(exist_ok=True)
    result=[audit(row['scene'],row['start']) for row in json.loads((GEOMETRY/'selection.json').read_text())['chosen']]
    assert all(r['seen_in_recent_ordinary']+r['all_recent_definitely_unseen']+r['unclear']==r['scored_new_rays'] for r in result)
    (out/'ordinary_history.json').write_text(json.dumps(result,indent=2))
    doc=['# 新显露表面在普通帧中的观测记录','', '分母为相对所有已提交 key8 关键帧新显露的有真值普通帧射线。检查自最近 key8 之后、当前帧之前的所有普通帧。只有 GT 深度与位姿确认看到了同一表面才计数。零个可见观测可能代表刚出现或缺少可判定的深度。视差为真值相机中心到同一世界点的两条视线夹角，取当前与此前已确认普通帧间最大值。离线几何统计没有使用预测模型；每条射线单独计数，同一物理表面可以多次出现。','', '| 片段 | 新面射线 | 已被普通帧看见 | 至少两个此前普通帧看见 | 可确认看见的点中，最大视差中位数 |','|---|---:|---:|---:|---:|']
    for r in result:
        doc.append(f"| {r['scene']} | {r['scored_new_rays']} | {r['seen_in_recent_ordinary']} ({r['seen_recent_pct']:.1f}%) | {r['seen_in_two_or_more']} | {r['median_max_parallax_on_confirmed_deg']:.2f}° |")
    (out/'ordinary_history.md').write_text('\n'.join(doc)+'\n');print('\n'.join(doc[-3:]))

if __name__=='__main__':main()
