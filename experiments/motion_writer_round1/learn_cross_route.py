"""Can short neural/PnP disagreements observed on earlier real writes calibrate live matched outputs?"""
from pathlib import Path
import json,sys
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/key4_refresh_value'))
from metrics import summarize_pose,teacher_scale
OUT=ROOT/'outputs/write_value_round1/learned'

def replay(path):
    with np.load(path) as z:
        commits,native,gt,ok,mp=[z[k] for k in ('commit','native_pose','gt_pose','ok','match_pose')]
    n=len(native);scale=teacher_scale(native,gt);anchor=0;hist=[];matches=[];obs=[]
    coeff={'plain':0.,'half_last':.5,'last':1.,'recent_median':1.,'opposite':-.5}
    prediction={k:native.copy() for k in coeff};pairs=[]
    for j in range(1,n):
        age=j-anchor;can=ok[j,age]
        if commits[j] or age>=4 or not can:
            if can:
                truth=np.linalg.solve(mp[j,age],native[j]);rate=np.r_[truth[:3,3],Rotation.from_matrix(truth[:3,:3]).as_rotvec()]/age
                hist.append(rate);obs.append(j)
            anchor=j
            continue
        matches.append(j)
        true=np.linalg.solve(mp[j,age],native[j]);actual=np.r_[true[:3,3],Rotation.from_matrix(true[:3,:3]).as_rotvec()]
        if hist:pairs.append((hist[-1]*age,actual))
        for method,gain in coeff.items():
            prediction[method][j]=mp[j,age]
            if not hist or not gain:continue
            u=(np.median(hist[-3:],axis=0) if method=='recent_median' else hist[-1])*gain*age
            D=np.eye(4);D[:3,3]=u[:3];D[:3,:3]=Rotation.from_rotvec(u[3:]).as_matrix();prediction[method][j]=mp[j,age]@D
    result={}
    for key,p in prediction.items():
        ee=summarize_pose(p,gt,scale,native_poses=native)
        T=np.linalg.inv(native[matches])@p[matches]
        result[key]={**ee,'native_rot':np.rad2deg(np.sqrt(np.mean(Rotation.from_matrix(T[:,:3,:3]).magnitude()**2))),
                     'native_t':scale*np.sqrt((np.linalg.norm(T[:,:3,3],axis=1)**2).mean())}
    return dict(path=str(path.relative_to(ROOT)),n=n,observed=len(obs),matched=len(matches),results=result)

def main():
    src=ROOT/'outputs'
    paths=sorted((src/'key4_effect_v2/train_pairs').glob('*.npz'))+sorted((src/'key4_refresh_value/pairs').glob('*.npz'))+sorted((src/'key4_effect_v2/test_pairs').glob('*.npz'))
    rows=[replay(p) for p in paths]; out={}
    for method in rows[0]['results']:
        ratios={}
        for metric in ('rpe_translation_m','rpe_rotation_deg','ate_local_sim3_m','native_rot','native_t'):
            r=[d['results'][method][metric]/d['results']['plain'][metric] for d in rows]
            ratios[metric]=dict(mean=np.mean(r),wins=sum(x<1 for x in r),count=len(r))
        out[method]=ratios
    print('windows',len(paths),'frames',sum(d['n'] for d in rows),'matched',sum(d['matched'] for d in rows))
    for k,rr in out.items(): print(k,[(metric,round(v['mean'],3),v['wins']) for metric,v in rr.items()])
    (OUT/'cross_route_bias.json').write_text(json.dumps(dict(scenario='Causal native-history Age4 deterministic anchor replay of fully recorded real LK/PnP alternatives. At a scheduled full native refresh ALSO do a matching attempt from the previous genuine anchor, then observe its discrepancy to this freshly-observed native pose. For ordinary matched outputs reuse per-age residual from last refresh in camera coordinates. Output only, same anchor and memory across treatments. No GT feature or future data; cost of extra matches not measured. Results equal-weight prefix/window ratios.',summary=out,rows=rows),indent=2,default=lambda a:a.item()))
if __name__=='__main__':main()
