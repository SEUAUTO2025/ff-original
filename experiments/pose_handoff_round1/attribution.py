"""Separate within-span motion and the moment a native forward takes over; aggregate by scene."""
import json,sys
from pathlib import Path
import numpy as np,pandas as pd
from replay import ROOT,OUT,go,teacher_scale
from metrics import translation_rpe_m,rotation_rpe_deg
def main():
    src=ROOT/'outputs'
    rows=[]
    for fol in (src/'key4_refresh_value/pairs',src/'key4_effect_v2/test_pairs'):
        for path in sorted(fol.glob('*.npz')):
            with np.load(path) as z:data={k:z[k] for k in z.files if k in ('scene','gt_pose','native_pose','commit','ok','match_pose')}
            ref=data['native_pose'];gt=data['gt_pose'];scale=teacher_scale(ref,gt);A=0;flags=['native']
            for i in range(1,len(ref)):
                lag=i-A;full=data['commit'][i] or lag>=4 or not data['ok'][i,lag]
                flags.append('refresh-bridge' if full and data['ok'][i,lag] else ('refresh-fail' if full else 'tracked'))
                if full:A=i
            flags=np.array(flags[1:])
            for mode in ('stock','bridge_0.5'):
                P,bridge,n=go(data,4,mode)
                for label in np.unique(flags):
                    sel=flags==label
                    rr=rotation_rpe_deg(P[:-1],P[1:],gt[:-1],gt[1:])[sel];tr=translation_rpe_m(P[:-1],P[1:],gt[:-1],gt[1:],scale)[sel]
                    rows.append(dict(seq=str(data['scene']),file=path.stem,mode=mode,kind=label,n=len(rr),t_sq=np.nansum(tr**2),r_sq=np.nansum(rr**2)))
    df=pd.DataFrame(rows)
    dd=df.groupby(['mode','kind']).agg({'n':'sum','t_sq':'sum','r_sq':'sum'});dd['rmse_m']=np.sqrt(dd['t_sq']/dd.n);dd['rmse_deg']=np.sqrt(dd['r_sq']/dd.n);dd.to_csv(OUT/'by_transition.csv')
    a=pd.read_csv(OUT/'replay.csv');a=a[(a['split']=='transfer')&(a.period==4)]; fs=['ate_local_sim3_m','ate_common_m','rpe_translation_m','rpe_rotation_deg']
    g=a[a['mode']=='bridge_0.5'].set_index(['scene','seq'])[fs]/a[a['mode']=='stock'].set_index(['scene','seq'])[fs]
    g=np.exp(np.log(g).groupby('scene').mean())
    rng=np.random.default_rng(55623);index=rng.integers(len(g),size=(10000,len(g)))
    boot=np.exp(np.log(g.values)[index].mean(axis=1));keys={}
    for j,k in enumerate(fs):
        keys[k]=dict(scene_geo_mean=np.exp(np.log(g[k]).mean()),scene_count=len(g),scenes_improved=int((g[k]<1).sum()),interval_95=np.quantile(boot[:,j],[.025,.975]).tolist())
    (OUT/'scene_intervals.json').write_text(json.dumps(keys,indent=2));print(dd[['n','rmse_m','rmse_deg']]);print(keys)
if __name__=='__main__':main()
