"""At periodically sampled mandatory native frames only, pay to try a counterfactual match.
Both the native output and the attempted match are deployment observables; no other teacher pair is read for a decision.
"""
from route import Clip,TABLES,DISCOVERY,OUT
from pathlib import Path
import json,csv,itertools
import numpy as np
class Shadow:
 def __init__(self,params,stride):
  self.p=params;self.stride=stride;self.lastcheck=-10**9;self.expires=-1;self.age=0;self.d=self.r=float('inf');self.credit=0;self.commits=0
 def request(self,i,commit,age):
  if commit:self.commits+=1
  # skip on frames that already need anchor refresh on original grid, or same anchor. Use raw indices, not GT.
  return bool(commit and i>=8 and (self.commits-1)%self.p['every']==0 and (i-7)%4!=0 and 1<=age<=8 and self.p['dt']>0)
 def observe(self,i,ref_age,ok,rel_depth,rot_deg):
  self.lastcheck=i;self.age=ref_age
  if ok and np.isfinite(rel_depth+rot_deg):
   self.r=rot_deg;self.d=rel_depth
  else:self.r=self.d=float('inf')
  self.expires=i+self.p['window'];self.credit=self.p['credits']
 def act(self,i,commit,age):
  reg=(i<8 or (i-7)%4==0)
  factor=1 if self.age<1 else max(1,age/self.age)
  safe=self.credit>0 and i<=self.expires and self.d*factor<=self.p['dt'] and self.r*factor<=self.p['rt']
  if commit:return True,reg or (safe and self.p['promote'])
  if reg and safe and age<=self.p['maxgap'] and self.p['skip']:
   self.credit-=1;return False,False
  if not reg and age>10:return True,True
  return reg,reg

class Eval(Clip):
 def __init__(self,f):
  super().__init__(f)
  with np.load(f) as z:
   P=z['native_pose'][:,None,:3,:3];M=z['match_pose'][:,:,:3,:3];R=np.swapaxes(P,-1,-2)@M
  skew=np.stack([R[...,2,1]-R[...,1,2],R[...,0,2]-R[...,2,0],R[...,1,0]-R[...,0,1]],-1)
  self.angle=np.rad2deg(np.arctan2(np.linalg.norm(skew,axis=-1),np.trace(R,axis1=-1,axis2=-2)-1))
 def score(self,p):
  policy=Shadow(p,self.stride);n=self.n;ages=np.zeros(n,int);a=self.i[0];fails=shadows=shsuccess=0;extrarp=0
  for k in range(1,n):
   i=self.i[k];age=i-a
   if policy.request(i,self.c[k],age):
    shadows+=1
    ok=self.ok[k,age]
    policy.observe(i,age,ok,self.dep[k,age],self.angle[k,age])
    shsuccess+=ok
   full,up=policy.act(i,self.c[k],age)
   if self.c[k] and up and (i-7)%4!=0:extrarp+=1
   if not full:
    assert age<self.ok.shape[1]
    if self.ok[k,age]:ages[k]=age
    else:up=True;fails+=1
   if up:a=i
  j=ages;i=np.arange(n);k=i[:-1];rr=(k,j[:-1],j[1:])
  native=(j==0).sum()
  # Counts include common start; timings are workload estimates (not wall FPS);
  # proactively attempted, failed and shadow matches all charged full 9 ms regardless of actual early return;
  # extra anchor creation at a commit receives pessimistic additional 1ms relative to the ordinary native pass.
  attempts=n-native+fails+shadows
  return np.array([np.sqrt(self.a[i,j].mean()),np.sqrt(self.tr[rr].mean()),np.sqrt(self.rr[rr].mean()),100*np.where(j,self.dep[i,j],0).mean(),native,fails,shadows,attempts,extrarp,40*native+9*attempts+extrarp])
def main():
 name=OUT/'shadow_selected.json'
 base=dict(every=4,rt=0,dt=0,credits=1,maxgap=6,window=12,promote=True,skip=True)
 clips=[Eval(f) for f in sorted(TABLES.glob('*.npz')) if f.stem.startswith(DISCOVERY)];assert len(clips)==6
 b=np.stack([c.score(base) for c in clips]); fn=[]
 for ev,(rt,dt),(win,credit),maxgap,act in itertools.product((2,4),((.12,.012),(.25,.025),(.50,.045),(1.,.07)),((8,1),(16,2),(32,3)),(4,6,8),('promote_skip','skip_only')):
  p=dict(every=ev,rt=rt,dt=dt,credits=credit,maxgap=maxgap,window=win,promote=act=='promote_skip',skip=True)
  r=np.stack([c.score(p) for c in clips]);ratios=r[:,[0,1,2,9]]/b[:,[0,1,2,9]];dep=r[:,3]-b[:,3]
  # prioritize safety (unlike initial overlap rule).
  valid=(ratios[:,0].mean()<=1.02 and ratios[:,0].max()<=1.10 and ratios[:,1].mean()<=1.04 and ratios[:,2].mean()<=1.04 and dep.mean()<=.10 and dep.max()<=.45)
  score=ratios[:,3].mean()+max(0,ratios[:,0].mean()-.98)*.3
  fn.append(dict(params=p,cost_ratio=ratios[:,3].mean(),score=float(score),ATE_ratio=ratios[:,0].mean(),depth_delta=dep.mean(),valid=bool(valid),shadow_total=int(r[:,6].sum())))
 elig=[z for z in fn if z['valid']];best=min(elig or fn,key=lambda x:x['score']);choose=bool(elig and best['cost_ratio']<0.98)
 frozen=dict(best_shadow=best,deploy_over_fixed=choose,baseline=base,discovery=[c.name for c in clips],cost_model='40ms native +9ms for each successful, failed or probe match +1ms per extra anchor promotion; require predicted savings >2% for deployment')
 if name.exists():assert json.loads(name.read_text())==frozen
 name.write_text(json.dumps(frozen,indent=2));(OUT/'shadow_grid.json').write_text(json.dumps(fn))
 h=[Eval(f) for f in sorted(TABLES.glob('*.npz')) if not f.stem.startswith(DISCOVERY)]
 rows=[]
 for c in clips+h:
  for label,p in [('fixed',base),('best_shadow',best['params'])]:
   y=c.score(p);rows.append(dict(clip=c.name,split='discovery' if c in clips else 'heldout',policy=label,ate=y[0],tr=y[1],rot=y[2],depth=y[3],native=int(y[4]),fail=int(y[5]),shadow=int(y[6]),attempts=int(y[7]),extra_promote=int(y[8]),ms_model=y[9]))
 with (OUT/'shadow_original.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print(frozen)
 for group in ('discovery','heldout'):
  a=[v for v in rows if v['split']==group and v['policy']=='fixed'];s=[v for v in rows if v['split']==group and v['policy']=='best_shadow']
  print(group, 'clips',len(s),'ATE ratio',np.mean([u['ate']/v['ate'] for u,v in zip(s,a)]),'depth delta',np.mean([u['depth']-v['depth'] for u,v in zip(s,a)]),'native',sum(v['native'] for v in a),sum(v['native'] for v in s),'probes',sum(v['shadow'] for v in s),'costratio',np.mean([u['ms_model']/v['ms_model'] for u,v in zip(s,a)]))
if __name__=='__main__':main()
