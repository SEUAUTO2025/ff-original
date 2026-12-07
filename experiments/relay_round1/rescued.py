"""How accurate would the accepted rescues be against GT and the actually paid native fallback?"""
import json
import numpy as np
from shared import Video,OUT,rangle
from analyze import read
def main():
    raw=read('recorded02_candidate.csv');v=Video('kitti/02','confirm/kitti-02/r0/8-stock')
    short=[];kept=[]
    for r in raw:
        if not r['accepted72']:continue
        t=int(r['frame']);a=int(r['anchor']);gt=np.linalg.solve(v.gt[t],v.gt[a]);p=np.linalg.solve(v.poses[t],v.poses[a]);n=np.linalg.norm(v.native_scale*p[:3,3]-gt[:3,3]);rot=rangle(gt[:3,:3].T@p[:3,:3])
        entry=[r['age'],r['translation_m'],r['rotation_deg'],n,rot]
        if r['actual']=='fallback' and not r['direct']:short.append(entry)
        if r['actual']=='match' and r['direct']:kept.append(entry)
    results={}
    for name,data in [('actual_fallback_rescued',short),('shared_matches',kept)]:
        x=np.array(data);r=np.sqrt((x[:,1:]**2).mean(0));md=np.median(x[:,1:],axis=0)
        results[name]=dict(n=len(x),neural_or_track='native fallback' if name=='actual_fallback_rescued' else 'original successful track',age=x[:,0].mean(),relay_tr_rmse=r[0],relay_rot_rmse=r[1],saved_tr_rmse=r[2],saved_rot_rmse=r[3],median_relay_tr=md[0],median_relay_rot=md[1],median_saved_tr=md[2],median_saved_rot=md[3])
    (OUT/'rescued_quality.json').write_text(json.dumps(results,indent=2))
    print(results)
if __name__=='__main__':main()
