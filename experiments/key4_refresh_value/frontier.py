"""Additional retrospective common-ATE/depth/rotation operating points; never used by the causal selector."""
from pathlib import Path
import json,csv
from dataclasses import replace
import numpy as np
from solve import Replay
from metrics import _alignment
from report import save
out=Path('outputs/key4_refresh_value')
def work(f):
 with np.load(f) as d:r=Replay(d)
 raw=r.edges
 b=r.report(r.fixed()); B=b['paid_total']; s,U,t=_alignment(r.p,r.gt)
 out=[]
 for name,alpha,beta,gamma in [('ate',1,0,0),('rot',0,1,0),('joint_ate',1,1,1),('joint_depth',1,1,4),('joint_rot',1,4,1),('joint_pose',4,1,1)]:
  r.edges=[{} for _ in raw]
  for i in range(1,r.n):
   for a,opts in raw[i].items():
    def e2(e):
     P=r.m[i,i-a] if e.kind=='match' else r.p[i]
     pos2=np.sum((s*U@P[:3,3]+t-r.gt[i,:3,3])**2)
     return replace(e,ang2=alpha*pos2/max(b['ate_common_m']**2,1e-16)+beta*e.ang2/max(b['rpe_rotation_deg']**2,1e-16)+gamma*e.dep/max(b['depth_teacher_absrel_pct']/100,1e-16))
    r.edges[i][a]=[e2(e) for e in opts]
  r.weight=0.;r.target='mixed';r.dynamic(B);r.edges=raw
  for budget in range(B+1):
   if not np.isfinite(r.opt[budget]):continue
   x=r.report(r.route(budget))
   passes=(all(x[k]<=1.05*b[k]+1e-8 for k in ['ate_common_m','rpe_rotation_deg','rpe_translation_m']) and x['depth_teacher_absrel_pct']<=b['depth_teacher_absrel_pct']+.20)
   out.append(dict(clip=f.stem,opt=name,paid=budget,baseline_paid=B,native=x['native_total'],baseline_native=b['native_total'],angle=x['rpe_rotation_deg'],trans=x['rpe_translation_m'],ate=x['ate_common_m'],depth=x['depth_teacher_absrel_pct'],near_quality=passes))
 return out
if __name__=='__main__':
 rows=[]
 for f in sorted((out/'pairs').glob('*.npz')):
  if f.name.endswith('partial.npz'):continue
  cache=f.with_suffix('.frontier.json')
  if not cache.exists():
   arr=work(f); cache.write_text(json.dumps(arr))
  rows+=json.loads(cache.read_text())
 save('frontier.csv',rows)
