"""Causal clock-only control for imitation: same supervision/family/selection, remove visual and coverage inputs and refit."""
from imitate import *
def load(f):
 c=prepare(f);c.X[:,:,3:]=0;return c
if __name__=='__main__':
 files=sorted(TABLES.glob('*.npz'));C=[load(f) for f in files if f.stem.startswith(DISCOVERY)];opts=[]
 for lam in [.35,.8,1.5,2.5,4.]:
  par=fit(C,lam)
  for cut in [-.5,-.25,0,.25,.5]:
   s=assess(C,[run(c,par,cut) for c in C])
   loss=sum(max(s[k]-lim,0.) for k,lim in [('ate',1.02),('tr',1.05),('rot',1.05),('depth',.12),('worst_ate',1.15),('worst_depth',.5)])
   opts.append((loss,s['native'],lam,cut,par))
 _,_,lam,cut,par=min(opts,key=lambda q:q[:2]);rr=[]
 for grp,fs in [('prev_holdout',[f for f in files if not f.stem.startswith(DISCOVERY)]),('new',sorted((OUT.parent/'confirm/pairs').glob('*.npz')))]:
  for f in fs:
   c=load(f);q=run(c,par,cut);rr.append(dict(split=grp,clip=c.name,ate=q[0],tr=q[1],rot=q[2],depth=q[3],native=int(q[4]),fallback=int(q[5])))
 with (OUT/'clock_only_imitation.csv').open('w') as fp:
  w=csv.DictWriter(fp,rr[0]);w.writeheader();w.writerows(rr)
 (OUT/'clock_ablation_spec.json').write_text(json.dumps(dict(lam=lam,cut=cut)))
