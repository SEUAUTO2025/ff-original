"""Shared realized Age8 anchor timeline, candidate cannot change what happens after a rescue."""
import json,cv2,numpy as np
from shared import Video,Anchor,trace,OUT,compact,save
from analyze import read
def run():
    m=json.loads((OUT/'locked.json').read_text())['selection'];v=Video('kitti/02','confirm/kitti-02/r0/8-stock')
    direct={int(r['frame']):r for r in read('recorded02.csv')}
    out=[];last=7
    for i in range(8,len(v.sec)):
        if v.actions[i] not in ('fallback','match'):last=i;continue
        if i==last+1:
            a=Anchor(v,last);gen=trace(v,a,m,min(12,len(v.sec)-last-1))
        r=next(gen);assert r['frame']==i
        if i>=32:
            x=compact(r);x.update(actual=v.actions[i],direct=direct[i]['accepted72'],direct_cpu=direct[i]['lk_pnp_cpu_ms'],direct_wall=direct[i]['lk_pnp_wall_ms']);out.append(x)
        if v.actions[i]=='fallback':last=i
    save(OUT/'recorded02_candidate.csv',out)
    agree=[x for x in out if (x['actual']=='match')==bool(x['direct'])]
    calc=lambda v:dict(n=len(v),recover=sum(x['actual']=='fallback' and x['accepted72'] for x in v),loss=sum(x['actual']=='match' and not x['accepted72'] for x in v),
            direct_ms=float(np.mean([x['direct_cpu'] for x in v])),candidate_ms=float(np.mean([x['lk_pnp_cpu_ms'] for x in v])))
    summary=dict(candidate=m,all_actual_events=calc(out),where_baseline_reproduced=calc(agree))
    (OUT/'recorded02_candidate.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':cv2.setNumThreads(1);run()
