"""Can cheap-branch observations + past matched differences forecast new depth differences?
Leave both clips of every evaluation sequence out of fit; nested equal feature-width control."""
import numpy as np, json
from pilot import OUT,REF,SPLIT,save
def pool(a): # T,72,128 -> T,6,8
 return a.reshape(len(a),6,12,8,16).mean((2,4))
def expand(a):return a.repeat(12,axis=1).repeat(16,axis=2)
def design(z,e):
 cut=len(REF);b=pool(z);ep=pool(e[:cut]);h,w=b.shape[1:]
 t=b[cut:];br=b[cut-1];hist=ep.mean(0);n=len(t)
 one=np.ones_like(t);G=lambda x: x.mean((1,2),keepdims=True)
 dz=t-br
 xx,yy=np.meshgrid(np.arange(w)/(w-1)-.5,np.arange(h)/(h-1)-.5)
 # Only B (=recent history branch) is visible at scored time. e[:cut] is earlier paired read.
 return np.stack([one,one*xx,one*yy,t,G(t)*one,dz,G(dz)*one,one*hist,one*hist.mean(),one*(ep[-1]-ep[0]),dz*hist,one*br],axis=-1),np.zeros_like(t)+hist
def fit(tr):
 x=np.concatenate([a.reshape(-1,a.shape[-1]) for a,b in tr]);y=np.concatenate([b.ravel() for a,b in tr])
 m=x[:,1:].mean(0);sd=x[:,1:].std(0).clip(1e-6);q=(x[:,1:]-m)/sd
 v=np.linalg.solve(q.T@q/len(q)+.1*np.eye(q.shape[1]),q.T@(y-y.mean())/len(q))
 return lambda x: (x[...,1:]-m)/sd@v+y.mean()
def main():
 rows=[]
 for seq,starts in SPLIT.items():
  for st in starts:
   f=lambda m:OUT/'outputs'/f"{seq.replace('/','_')}_{st}_{m}.npz"
   if not f('recent').exists():continue
   with np.load(f('recent')) as a,np.load(f('spread')) as b:z=np.log(a['Z']);e=np.log(b['Z'])-z
   x,h=design(z,e);rows.append((seq,st,x,h,e[len(REF):]))
 if len(rows)!=12:raise RuntimeError('expected 12 complete clips')
 summary=[]
 for seq,st,x,h,e in rows:
  others=[r for r in rows if r[0]!=seq]
  predict=fit([(r[2],pool(r[4])) for r in others]);pred=predict(x)
  # Frame-independent feature ablation: same number of columns, conceal new B output.
  nocur=lambda a:np.concatenate([a[...,:3],a[...,11:12],a[...,11:12].mean((1,2),keepdims=True)+np.zeros_like(a[...,4:5]),a[...,5:7]*0,a[...,7:10],a[...,10:11]*0,a[...,11:12]],axis=-1)
  p0=fit([(nocur(r[2]),pool(r[4])) for r in others])(nocur(x))
  d={'none':e,'past':e-expand(h),'current_lowcost_features':e-expand(pred),'past_only_regression':e-expand(p0),'oracle':e-expand(pool(e))}
  summary.append(dict(seq=seq,st=st,**{k:float(100*np.sqrt((v*v).mean())) for k,v in d.items()}))
 save(OUT/'forecast.json',dict(notes='LOSO diagnostic, 12 clips / six sequences; prediction of spread-vs-recent log depth difference, not deployment timing or GT accuracy',rows=summary,mean={k:float(np.mean([r[k] for r in summary])) for k in d}))
 print({k:round(float(np.mean([r[k] for r in summary])),4) for k in d})
if __name__=='__main__':main()
