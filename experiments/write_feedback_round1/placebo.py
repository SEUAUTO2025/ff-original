"""Control for ordinary drift between native readouts under already different long-term histories.

This is a retrospective negative control. Its 'no intervening skip' thresholds and pixels
do not affect the risk model or any online decision. Paired controls use the same video and a similar
pre-decision optical-flow magnitude plus raw span. Never treats these pairs as randomized interventions.
"""
import json,csv
import numpy as np
import cv2
from collect import BASE,DATA,OUT,CASES,FULL,FIELDS,Evidence,earlier_inputs,errors
from score import read,score,auc,corr,save
def samples(scene,folder,rows,span_paid):
    path=BASE/folder/scene.replace('/','-');m=json.loads((DATA/scene/'manifest.json').read_text())
    def get(k):
        with np.load(path/(k+'.npz')) as z:return {x:z[x].astype('float64') if x in ('poses','K') else z[x] for x in ('poses','depth','K','actions')}
    c,n,f=map(get,('clock','native_matched','age4'));sig=earlier_inputs(Evidence(m),c)
    full=np.flatnonzero(np.isin(c['actions'],list(FULL)))
    candidates=[]
    for a,b in ((x,y) for i,x in enumerate(full) for y in full[i+1:i+1+span_paid]):
        if a<8 or b-a<2 or a not in sig:continue
        if any(any(x not in FULL for x in (d['actions'][a],d['actions'][b])) for d in (n,f)):continue
        if any(np.any(d['actions'][a+1:b]=='cheap') for d in (c,n,f)):continue
        if not np.array_equal(c['actions'][a:b+1],n['actions'][a:b+1]):continue
        if span_paid==1 and any(np.any(~np.isin(d['actions'][a+1:b],['match'])) for d in (c,n,f)):continue
        inp=sig[a]
        if inp['ema'] is None:continue
        er=errors(c,n,a,b)
        if er is None:continue
        # The no-omission interval has no candidate decision j. Compare observable residual itself
        # and a motion control (both are genuinely common before each future interval).
        candidates.append(dict(r=int(a),u=int(b),signal=inp['now']['innovation'],flow=inp['now']['photo_flow'],delta_px=er[0]))
    used=set();paired=[]
    for row in rows:
        if row['scene']!=scene or not row['exact'] or not np.isfinite(row['ema_innovation']):continue
        span=row['following_read']-row['preceding_read'];flow=row['now_photo_flow']
        match=[(i,q) for i,q in enumerate(candidates) if i not in used and abs(q['u']-q['r']-span)<=1]
        if not match:continue
        i,q=min(match,key=lambda p:abs(np.log1p(p[1]['flow'])-np.log1p(flow))+.5*abs((p[1]['u']-p[1]['r'])-span)+abs(p[1]['r']-row['preceding_read'])/200)
        used.add(i)
        paired.append(dict(scene=scene,j=int(row['frame']),r=int(row['preceding_read']),u=int(row['following_read']),signal=row['now_innovation'],delta=row['delta_px'],control_r=q['r'],control_u=q['u'],control_signal=q['signal'],control_delta=q['delta_px'],eligible_controls=len(candidates)))
    print(scene,len(candidates),len(paired),flush=True)
    return paired
def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--allow-paid',action='store_true');a=p.parse_args()
    cv2.setNumThreads(1);d=read('held');rows=[];suffix='_paid' if a.allow_paid else ''
    for group,scene in CASES['held']:
        if not scene.startswith('vbr/') and scene!='kitti/00':continue
        rows+=samples(scene,group,d,3 if a.allow_paid else 1)
    if len(rows):save('no_omission'+suffix+'_pairs.csv',rows)
    info={}
    for scene in sorted({r['scene'] for r in rows}):
        rs=[r for r in rows if r['scene']==scene]
        if len(rs)<5:continue
        v=lambda k:np.array([r[k] for r in rs])
        info[scene]=dict(n=len(rs),skip_rho=corr(v('signal'),v('delta')),control_rho=corr(v('control_signal'),v('control_delta')),median_skip_px=float(np.median(v('delta'))),median_placebo_px=float(np.median(v('control_delta'))))
    (OUT/('no_omission'+suffix+'.json')).write_text(json.dumps(info,indent=2))
    print(info)
if __name__=='__main__':main()
