"""Freeze one cheap routing rule on three discovery scenes before running on three held-out scenes."""
import csv,json,numpy as np
from pathlib import Path
out=Path('outputs/key4_refresh_value')
def select():
 r=[x for x in csv.DictReader((out/'causal.csv').open()) if x['split']=='discovery'];by={}
 for x in r:by.setdefault(x['policy'],{})[x['clip']]=x
 b=by['fixed'];assert len(b)==6
 stats=[]
 for name,s in by.items():
  if not name.startswith('age') or name.startswith('age12'):continue
  vs=[]
  for key in b:
   a=s[key];z=b[key]
   vs.append([float(a['angle'])/float(z['angle']),float(a['trans'])/float(z['trans']),float(a['depth'])-float(z['depth']),float(a['native'])/float(z['native'])])
  vs=np.array(vs);mu=vs.mean(0)
  good=bool(mu[0]<=1.05 and mu[1]<=1.05 and mu[2]<=.20 and max(vs[:,2])<=.75)
  stats.append(dict(name=name,rot_ratio=mu[0],trans_ratio=mu[1],depth_delta_pp=mu[2],native_ratio=mu[3],passes=good))
 ok=[x for x in stats if x['passes'] and x['native_ratio']<1]
 # Fixed age4/no guard as a negative control if none meet thresholds; never selected on held-out values.
 name=min(ok,key=lambda x:(x['native_ratio'],x['rot_ratio'],x['depth_delta_pp']))['name'] if ok else 'age4_cov0.00'
 a,t=name[3:].split('_cov')
 res=dict(name=name,age=int(a),coverage=float(t),discovery_passed=bool(ok),candidates=stats,criteria='mean relative rotation/translation <=1.05; mean teacher depth AbsRel increase <=0.20pp, worst <=0.75pp; minimize native fraction, 6 discovery windows; no GT during deployment')
 (out/'selection.json').write_text(json.dumps(res,indent=2));return res
if __name__=='__main__':print(select()['name'])
