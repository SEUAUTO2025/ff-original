"""Within fixed observed Age8 timelines, test the 02-selected relay. A later real fallback always resets
the reference in replay even when a candidate would have avoided paying for it. No causal FPS claim."""
import cv2,json,numpy as np
from shared import OUT,Video,Anchor,trace,save,rangle
RUNS=[('kitti/07','handoff/live/kitti-07/r0/8-stock'),('7scenes/fire','handoff/live/7scenes-fire/r0/8-stock'),('vbr/pincio_train0_processed_aligned','handoff/live/vbr-pincio_train0_processed_aligned/r0/8-stock'),
      ('7scenes/redkitchen','confirm/7scenes-redkitchen/r0/8-stock'),('vbr/campus_train1_processed_aligned','confirm/vbr-campus_train1_processed_aligned/r0/8-stock')]
def replay(seq,src):
    v=Video(seq,src);last=7;out=[]
    for i in range(8,len(v.actions)):
        if v.actions[i] not in ('fallback','match'):last=i;continue
        if i==last+1:
            a=Anchor(v,last);n=min(12,len(v.sec)-1-last)
            srcs={m:trace(v,a,m,n) for m in ['direct','relay']}
        x,y=[next(srcs[m]) for m in ('direct','relay')];assert x['frame']==y['frame']==i
        if i>=32:
            t=np.linalg.solve(v.poses[i],v.poses[last]);g=np.linalg.solve(v.gt[i],v.gt[last])
            out.append(dict(scene=seq,raw=i,age=i-last,actual=v.actions[i],direct=x['accepted72'],relay=y['accepted72'],d_cost=x['lk_pnp_cpu_ms'],r_cost=y['lk_pnp_cpu_ms'],d_rot=x['rotation_deg'],r_rot=y['rotation_deg'],d_tr=x['translation_m'],r_tr=y['translation_m'],actual_rot=rangle(g[:3,:3].T@t[:3,:3]),actual_tr=np.linalg.norm(v.native_scale*t[:3,3]-g[:3,3])))
        if v.actions[i]=='fallback':last=i
    return out
def summarize(seq,rows):
    n=len(rows);trusted=[r for r in rows if bool(r['direct'])==(r['actual']=='match')];q=[r for r in trusted if not r['direct'] and r['relay']];lost=[r for r in trusted if r['direct'] and not r['relay']]
    avg=lambda x,k:float(np.mean([r[k] for r in x]))
    rms=lambda x,k:float(np.sqrt(np.mean([r[k]**2 for r in x]))) if x else None
    return dict(scene=seq,n=n,original_fallback=sum(r['actual']=='fallback' for r in rows),reproduced=len(trusted),rescue=len(q),lost=len(lost),cpu_direct_ms=avg(rows,'d_cost'),cpu_relay_ms=avg(rows,'r_cost'),rescued_relay_rot=rms(q,'r_rot'),rescued_actual_rot=rms(q,'actual_rot'),rescued_relay_tr=rms(q,'r_tr'),rescued_actual_tr=rms(q,'actual_tr'))
if __name__=='__main__':
    cv2.setNumThreads(1);rows=[];summary=[]
    assert json.loads((OUT/'locked.json').read_text())['selection']=='relay'
    for seq,src in RUNS:
        q=replay(seq,src);rows+=q;p=summarize(seq,q);summary.append(p);print(p,flush=True)
    save(OUT/'route_transfer.csv',rows);(OUT/'route_transfer.json').write_text(json.dumps(summary,indent=2))
