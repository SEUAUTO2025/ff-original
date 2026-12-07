"""Conservative sequence-crossfitted refresh controller. No heldout clips enter fit or parameter selection.
g.decide uses the original ten cheap scalar features only. History writes follow Uniform320.
"""
from pathlib import Path
import numpy as np,json,csv,sys,hashlib
from functools import lru_cache
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'outputs/key4_effect_v2';DEST=BASE/'controller'
sys.path.insert(0,str(ROOT/'experiments/key4_effect_round'))
from imitate import prepare,assess,DISCOVERY,TABLES,run as run_v1
from route import Clip
OLD=ROOT/'outputs/key4_effect_round'
KEYS=('ate','tr','rot','depth','native','fallback')
def save(path,data):
 t=path.with_suffix('.partial');t.write_text(json.dumps(data,indent=2,allow_nan=False));t.replace(path)
def expand(x):
 # same 10 raw inputs as v1. Separate motion per age and appearance jump from past trend.
 age=np.maximum(x[...,0],.25)
 return np.concatenate([x,(x[...,4]/age)[...,None],(x[...,9]-x[...,4]/(4*age))[...,None],(x[...,4]-x[...,8])[...,None],(x[...,3]/age)[...,None]],axis=-1)
def phi(x,mu,sd,qt):
 v=np.clip((x-mu)/sd,-4,4)
 return np.concatenate([np.ones_like(v[...,:1]),v,np.maximum(v-qt,0),v[...,0:1]*v[...,3:10]],axis=-1)
def fit(cs,Y,reg=.02):
 # Each clip contributes equal squared-loss mass; each state age group is represented.
 xx=np.concatenate([v[0] for v in cs]);yy=np.concatenate([Y[j] for _,j in cs]);weight=np.concatenate([np.full(len(x),1/len(x)/len(cs)) for x,_ in cs]);mu=np.average(xx,axis=0,weights=weight);sd=np.sqrt(np.average((xx-mu)**2,axis=0,weights=weight)).clip(.004,None);qt=np.quantile((xx-mu)/sd,.60,axis=0);P=phi(xx,mu,sd,qt)
 w=np.linalg.solve((P.T*weight)@P+reg*np.eye(P.shape[1]),(P.T*weight)@yy)
 return dict(mu=mu,sd=sd,qt=qt,w=w)
class Controller:
 def __init__(self,models,conf):
  self.con=conf;self.m={k:np.stack([p[k] for p in models]) for k in ('mu','sd','qt','w')}
 @classmethod
 def load(cls,path=None):
  path=Path(path or DEST); conf=json.loads((path/'frozen.json').read_text());w=np.load(path/'ensemble.npz');ls=[dict((k,w[k][i]) for k in w.files) for i in range(len(w['mu']))];return cls(ls,conf['parameters'])
 def stats(self,x):
  f=expand(np.asarray(x));m=self.m
  if f.ndim==1:ps=(phi(f,m['mu'],m['sd'],m['qt'])*m['w']).sum(-1)
  else:ps=np.stack([phi(f,a,b,d)@w for a,b,d,w in zip(m['mu'],m['sd'],m['qt'],m['w'])],axis=-1)
  return ps.mean(axis=-1),ps.std(axis=-1)
 def decide(self,raw_id,is_commit,anchor_raw,stride,x10):
  if raw_id<8 or is_commit or raw_id-anchor_raw>=self.con['maxage']:return True,True
  age=raw_id-anchor_raw; reg=(raw_id-7)%4==0;mu,sd=self.stats(x10)
  # Hysteresis about the fixed Key4 choice. Weak/unconfident evidence never changes default schedule.
  native=mu-self.con['cut']>=(-1 if reg else 1)*self.con['consensus']*sd
  return bool(native),bool(native)
def terms(c):
 n=c.n;I=[];J=[];K=[];weights=np.array([.45,.15,.2,.2]) # position, trans, rot, dense teacher
 den=np.maximum([*np.square(c.base[:3]),c.base[3]/100],1e-8)
 cost=np.zeros((n,10,2));ok=np.zeros((n,10),bool);samples=[];xx=[]
 for i in range(1,n):
  for a in range(1,min(9,i)+1):
   prev=a-1
   if prev and not c.ok[i-1,prev]:continue
   if c.c[i]:continue
   for k in (0,1):
    h=a if k else 0
    if k and not c.ok[i,h]:continue
    val=np.array([c.a[i,h],c.tr[i-1,prev,h],c.rr[i-1,prev,h],c.dep[i,h] if h else 0])
    cost[i,a,k]=(val/den)@weights
   ok[i,a]=c.ok[i,a]
   # Downweight boundary conditions by only learning on shifts with room for future costs.
   if a<9 and i<n-8:xx.append(expand(c.X[i,a]));samples.append((i,a))
 # Commit is native whichever previous output was used; relative error depends on it!
 for i in np.where(c.c)[0]:
  if i==0:continue
  for a in range(1,min(i,9)+1):
   prev=a-1
   if not prev or c.ok[i-1,prev]:
    cost[i,a,0]=np.dot(np.array([c.a[i,0],c.tr[i-1,prev,0],c.rr[i-1,prev,0],0])/den,weights)
 return cost,ok,np.array(samples),np.array(xx)
def teacher(c,t,lam,gamma):
 cost,ok,indices,x=t; n=c.n;V=np.zeros((n+1,11));Q=np.zeros_like(V)
 for i in range(n-1,0,-1):
  # Costs denominated in clip-normalized geometry loss; + lambda = native cost premium over match.
  heavy=cost[i,1:10,0]+lam+gamma*V[i+1,1]
  cheap=cost[i,1:10,1]+gamma*V[i+1,2:11]
  # Fixed fallback if refused/fails: same output + state as heavy (but a failed match is an extra cost).
  cheap=np.where(ok[i,1:10],cheap,heavy+.18*lam)
  V[i,1:10]=heavy if c.c[i] else np.minimum(heavy,cheap)
  V[i,9]=heavy[-1]
  Q[i,1:10]=cheap-heavy
 return np.clip(Q[indices[:,0],indices[:,1]],-5,5)
def route_c(c,s,par):
 n=c.n;i=np.arange(n);j=np.zeros(n,int);a=0;fail=0;P=[];mu,dev=s
 for t in range(1,n):
  age=t-a;reg=(c.i[t]-7)%4==0
  h=c.c[t] or age>=par['maxage'] or (mu[t,age]-par['cut']>=(-1 if reg else 1)*par['consensus']*dev[t,age])
  if h:a=t
  elif c.ok[t,age]:j[t]=age
  else:a=t;fail+=1
 k=i[:-1];q=k,j[:-1],j[1:];return np.array([np.sqrt(c.a[i,j].mean()),np.sqrt(c.tr[q].mean()),np.sqrt(c.rr[q].mean()),100*np.where(j,c.dep[i,j],0).mean(),(j==0).sum(),fail])
def trainfiles():
 fs=[f for f in sorted(TABLES.glob('*.npz')) if f.stem.startswith(DISCOVERY)]
 for tag in ['kitti-06','7scenes-stairs','vbr-ciampino_train1_processed_aligned']:
  for start in (95,255):
   fs.append(BASE/'train_pairs'/f'{tag}_{start}.npz')
 missing=[str(f) for f in fs if not f.exists()]
 if missing:raise FileNotFoundError(missing)
 assert len(fs)==12;return fs
def pack(f):
 cache=DEST/'cache';cache.mkdir(exist_ok=True,parents=True);name=cache/(f.stem+'.npy');c=Clip(f)
 if name.exists():c.X=np.load(name);c.base=c.run({'family':'fixed'})
 else:c=prepare(f);np.save(name,c.X)
 return c
def train():
 files=trainfiles();C=[pack(f) for f in files];scene=[c.name.rsplit('_',1)[0] for c in C];S=sorted(set(scene));assert len(S)==6
 tt=[terms(c) for c in C];M={};grid=[]
 for lam in [.45,.9,1.8]:
  for gamma in [.85,1.]:
   Y=[teacher(c,t,lam,gamma) for c,t in zip(C,tt)];models={}
   def fit_omit(omit):
    omit=tuple(sorted(omit))
    if omit not in models:
     use=[(t[-1],j) for j,t in enumerate(tt) if scene[j] not in omit]
     models[omit]=fit(use,Y)
    return models[omit]
   # Each test fold is an entire scene including both segments, and every ensemble member excludes that scene.
   V=[]
   for c,test in zip(C,scene):
    ms=[fit_omit([test,o]) for o in S if o!=test];V.append(Controller(ms,{}).stats(c.X))
   M[lam,gamma]=[fit_omit([s]) for s in S]
   for cut in [-.6,-.35,-.12,.12,.35,.6]:
    for cons in [0.,.65,1.5]:
     for age in [6,9]:
      cfg=dict(lam=lam,gamma=gamma,cut=cut,consensus=cons,maxage=age);vs=[route_c(c,u,cfg) for c,u in zip(C,V)];a=assess(C,vs)
      R=np.stack(vs)/np.maximum(np.stack([c.base for c in C]),1e-8);D=np.array([v[3]-c.base[3] for c,v in zip(C,vs)])
      # Validation cost counts known fallback overhead; crossvalidated robustness replaces train set fitting.
      cost=np.mean([(v[4]+.18*v[5])/(c.base[4]+.18*c.base[5]) for c,v in zip(C,vs)])
      breaches=[max(0.,a[k]-lim) for k,lim in [('ate',1.025),('tr',1.06),('rot',1.06),('depth',.16)]]
      risk=np.mean(np.maximum(R[:,0]-1.12,0)) + .20*np.mean(np.maximum(D-.55,0))
      value=cost+3*sum(breaches)+2.5*risk
      grid.append(dict(config=cfg,cv=a,value=float(value),cost=float(cost),risk=float(risk)))
 best=min(grid,key=lambda r:(r['value'],r['risk'],r['config']['maxage']));cfg=best['config'];ens=M[cfg['lam'],cfg['gamma']]
 raw=dict(parameters=cfg,selection=best,discovery=scene,protocol='Leave-one-scene-out for scoring (each fold 5 disagreement estimators trained on 4 other scenes); final ensemble 6 leave-one-scene-out fits. Discounted dynamic-program native vs matching advantage with native cost on unchanged original history. Match failures count native plus failed-match overhead. Pre-forward original 32x18 grayscale cheap features, no current native/GT/future image at runtime.')
 np.savez(DEST/'ensemble.npz',**{k:np.stack([m[k] for m in ens]) for k in ens[0]})
 save(DEST/'frozen.json',raw);save(DEST/'training_grid.json',grid)
 print('FROZEN',raw,flush=True)
def evaluate():
 p=Controller.load();prior=OLD/'imitation';z=np.load(prior/'frozen_fit.npz');v1=[z[k] for k in ('mu','sd','qt','w')];cut=json.loads((prior/'frozen.json').read_text())['threshold'];clock=json.loads((OLD/'route_selected.json').read_text())['clock_params'];rr=[];sums={}
 fs=list(TABLES.glob('*.npz'))
 groups={'discovery_fit':trainfiles(),'old_holdout':[f for f in sorted(fs) if not f.stem.startswith(DISCOVERY)],'old_confirm':sorted((OLD/'confirm/pairs').glob('*.npz'))}
 for label in ('blind_pairs','test_pairs','valid_pairs'):
  paths=sorted((BASE/label).glob('*.npz'))
  if paths:groups['new_unseen']=paths;break
 for name,files in groups.items():
  C=[pack(f) for f in files];res={}
  for key,jobs in [('fixed',[c.base for c in C]),('clock',[c.run(clock) for c in C]),('v1',[run_v1(c,v1,cut) for c in C]),('v2',[route_c(c,p.stats(c.X),p.con) for c in C]),('v2_no_uncertainty_band',[route_c(c,p.stats(c.X),dict(p.con,consensus=0.)) for c in C])]:
   res[key]=assess(C,jobs)
   for c,y in zip(C,jobs):rr.append(dict(split=name,clip=c.name,rule=key,**dict(zip(KEYS,y.tolist()))))
  sums[name]=res;print(name,'v1',res['v1'],'v2',res['v2'],flush=True)
 with (DEST/'eval.csv').open('w') as fp:w=csv.DictWriter(fp,rr[0]);w.writeheader();w.writerows(rr)
 save(DEST/'eval_summary.json',sums)
if __name__=='__main__':
 DEST.mkdir(exist_ok=True,parents=True)
 if not (DEST/'frozen.json').exists():train()
 evaluate()
