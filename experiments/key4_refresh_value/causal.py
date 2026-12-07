"""Causal frozen schedules: no GT/teacher/future coverage in routing."""
from pathlib import Path
import sys,numpy as np,json
from metrics import summarize_pose,teacher_scale

def routes(d):
 p=d['native_pose'];c=d['commit'];r=d['regular'];m=d['match_pose'];ok=d['ok'];z=d['depth_rel'];cov=d['coverage'];gt=d['gt_pose']
 results=[]
 for name,age,threshold in [('fixed',0,0),('free_commit_same_schedule',0,0)]+[(f'age{a}_cov{t:.2f}',a,t) for a in (4,6,8,12) for t in (0,.90,.94,.97)]:
  P=[p[0]]; a=0;prev=1.; D=0.;paid=0;fail=0;attempts=0
  for i in range(1,len(c)):
   gap=i-a
   if c[i]:
    P.append(p[i])
    if r[i] or name!='fixed': a=i;prev=1.
    continue
   refresh=r[i] if not age else (gap>=age or prev<threshold)
   if not refresh:
    attempts+=1
    if ok[i,gap]:
     P.append(m[i,gap]);prev=cov[i,gap];D+=z[i,gap];continue
    fail+=1
   P.append(p[i]); a=i;prev=1.;paid+=1
  row=summarize_pose(P,gt,teacher_scale(p,gt),native_poses=p)
  row.update(policy=name,n=len(p),depth_pct=100*float(D)/len(p),paid=paid,native=1+int(c[1:].sum())+paid,fail=fail,attempts=attempts)
  results.append(row)
 return results
if __name__=='__main__':
 for f in sys.argv[1:]:
  f=Path(f)
  with np.load(f) as d:res=routes(d)
  o=f.with_suffix('.causal.json');t=o.with_suffix('.tmp');t.write_text(json.dumps(res,indent=1));t.replace(o)
