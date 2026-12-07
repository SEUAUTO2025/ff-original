"""Offline oracle imitation using a causal image-only pre-forward controller.
Only discovery clips train/select the predictor. Not an implementation of the cited papers.
"""
from pathlib import Path
import itertools,sys,json,csv,math
import numpy as np
from PIL import Image
from route import Clip,DISCOVERY,ROOT,TABLES
OUT=ROOT/'outputs/key4_effect_round/imitation'
WEIGHTS=(.5,.20,.15,.15) # emphasize camera position
def prepare(f):
 c=Clip(f);z=np.load(f);ds=str(z['dataset']);sc=str(z['scene']);z.close()
 paths=json.loads((ROOT/'evaluation/lingbot2_vs_abot_20261130/data'/ds/sc/'manifest.json').read_text())['images']
 pix=[]
 for i in c.i:
  with Image.open(paths[i]) as im:pix.append(np.array(im.convert('L').resize((32,18),Image.Resampling.BILINEAR),float)/255.)
 pix=np.stack(pix);c.X=np.zeros((c.n,13,10))
 for i in range(1,c.n):
  for age in range(1,min(i,12)+1):
   a=i-age;u,v=pix[i],pix[a];diff=u-v;last=pix[i-1]-v
   # All input pixels come from current, previous, or already selected reference.
   contrast=(2*np.mean((u-u.mean())*(v-v.mean()))+.0009)/(u.var()+v.var()+.0009)
   oldcov=(1-c.cov[i-1,age-1]) if age>1 and c.ok[i-1,age-1] else 0.
   c.X[i,age]=[age/4,min((8-int(c.i[i]))%c.stride,12)/6,float((int(c.i[i])-7)%4==0),oldcov,abs(diff).mean(),abs(diff-diff.mean()).mean(),1-contrast,np.quantile(abs(diff),.85),abs(last).mean(),abs(u-pix[i-1]).mean()]
 c.base=c.run({'family':'fixed'})
 return c
def samples(c,lam):
 # Full calls on writes always promote. Future RGB/GT used exclusively in the discovery teacher.
 b=c.base;den=[max(b[0]**2,1e-10),max(b[1]**2,1e-10),max(b[2]**2,1e-10),max(b[3]/100,1e-10)]
 n=c.n;V=np.zeros((n+1,14));X=[];Y=[]
 for i in range(n-1,0,-1):
  for age in range(1,min(12,i)+1):
   old=age-1
   if old and not c.ok[i-1,old]:continue
   def loss(h):
    val=[c.a[i,h],c.tr[i-1,old,h],c.rr[i-1,old,h],c.dep[i,h] if h else 0]
    return sum(w*x/y for w,x,y in zip(WEIGHTS,val,den))
   heavy=loss(0)+lam+V[i+1,1]
   if c.c[i] or age>=12 or not c.ok[i,age]:
    V[i,age]=heavy;continue
   cheap=loss(age)+V[i+1,age+1]
   V[i,age]=min(heavy,cheap)
   if i<n-8 and age<=8:
    X.append(c.X[i,age]);Y.append(np.clip(cheap-heavy,-4,4))
 return np.array(X),np.array(Y)
def basis(x,mu,sd,qt):
 t=np.clip((x-mu)/sd,-5,5)
 return np.concatenate([np.ones((*t.shape[:-1],1)),t,*[np.maximum(t-q,0) for q in qt],t[...,0:1]*t[...,3:]],axis=-1)
def fit(C,lam):
 x,y=map(np.concatenate,zip(*[samples(c,lam) for c in C]));mu=x.mean(0);sd=x.std(0).clip(.005,None);qt=np.quantile((x-mu)/sd,[.25,.65],axis=0);X=basis(x,mu,sd,qt)
 return mu,sd,qt,np.linalg.solve(X.T@X+.015*len(X)*np.eye(X.shape[1]),X.T@y)
def run(c,param,cut):
 mu,sd,qt,w=param;pred=basis(c.X,mu,sd,qt)@w
 n=c.n;k=np.arange(n-1);j=np.zeros(n,int);a=0;fail=0
 for i in range(1,n):
  h=i-a
  if c.c[i] or h>=9 or pred[i,h]>=cut:a=i
  elif c.ok[i,h]:j[i]=h
  else:a=i;fail+=1
 q=(k,j[:-1],j[1:]);return np.array([np.sqrt(c.a[np.arange(n),j].mean()),np.sqrt(c.tr[q].mean()),np.sqrt(c.rr[q].mean()),100*np.where(j,c.dep[np.arange(n),j],0).mean(),(j==0).sum(),fail])
def assess(C,vs):
 b=np.stack([c.base for c in C]);v=np.stack(vs);r=(v[:,:3]/b[:,:3]).mean(0)
 return dict(ate=r[0],tr=r[1],rot=r[2],depth=(v[:,3]-b[:,3]).mean(),native=(v[:,4]/b[:,4]).mean(),worst_ate=(v[:,0]/b[:,0]).max(),worst_depth=(v[:,3]-b[:,3]).max())
def main():
 OUT.mkdir(exist_ok=True,parents=True);files=sorted(TABLES.glob('*.npz'));C=[prepare(f) for f in files if f.stem.startswith(DISCOVERY)]
 trials=[]
 for lam in [.35,.8,1.5,2.5,4.]:
  param=fit(C,lam)
  for cut in [-.5,-.25,0,.25,.5]:
   a=assess(C,[run(c,param,cut) for c in C])
   v=sum(max(a[k]-v,0.) for k,v in [('ate',1.02),('tr',1.05),('rot',1.05),('depth',.12),('worst_ate',1.15),('worst_depth',.5)])
   trials.append((v,a['native'],lam,cut,a,param))
 v,_,lam,cut,a,param=min(trials,key=lambda x:(x[0],x[1]))
 record=dict(training='6 discovery clips only; ridge fit to bounded-horizon hindsight advantage; no GT or native visual features in deployment',lambda_native=lam,threshold=cut,train_pass=bool(v<1e-10),train=a)
 (OUT/'frozen.json').write_text(json.dumps(record,indent=2));np.savez(OUT/'frozen_fit.npz',mu=param[0],sd=param[1],qt=param[2],w=param[3])
 H=[prepare(f) for f in files if not f.stem.startswith(DISCOVERY)]
 rr=[]
 for d,clips in [('discovery',C),('heldout',H)]:
  for c in clips:
   for method,y in [('fixed',c.base),('imitation',run(c,param,cut))]:
    rr.append(dict(group=d,clip=c.name,method=method,ate=y[0],tr=y[1],rot=y[2],depth=y[3],native=int(y[4]),fallback=int(y[5])))
 with (OUT/'scores.csv').open('w') as f:
  wr=csv.DictWriter(f,rr[0]);wr.writeheader();wr.writerows(rr)
 print(json.dumps(dict(frozen=record,holdout=assess(H,[run(c,param,cut) for c in H])),indent=2))
if __name__=='__main__':main()
