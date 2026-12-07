"""Affordable online time/coverage schedule; GT/calibration is confined to offline selection."""
from pathlib import Path
import csv,json,math,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/key4_refresh_value'))
from metrics import _alignment,_rotation
OUT=ROOT/'outputs/key4_effect_round'
TABLES=ROOT/'outputs/key4_refresh_value/pairs'
DISCOVERY=('kitti-09_','7scenes-chess_','vbr-diag_')
def decide(params,raw_id,is_commit,anchor_raw,last_cov,last_match_age,commit_stride):
    """Pure online. raw_id is absolute zero-index. Inputs except future commit clock are causal; original Uniform320 already uses full sequence length."""
    if raw_id<8:return True,True
    P=params; kind=P['family']; age=raw_id-anchor_raw
    if kind=='fixed':
        promote=(raw_id-7)%4==0
        return bool(is_commit or promote),bool(promote)
    if is_commit:return True,True
    rem=(-(raw_id-8))%commit_stride
    if kind=='phase':
        due=(((raw_id-7)%P['period'])==0 and age>=P['minage']) or age>=P['period']+P['minage']
    else:due=(age>=P['period'])
    # Defer a paid refresh just before the next mandatory forward; do not
    # continue if the inferred support of the last anchor is deteriorating.
    if due and rem<=P['merge'] and age+rem<=10:due=False
    if last_match_age and P.get('risk',0)>0 and age>=2:
        # Extrapolate support loss per frame from the last accepted age; compare
        # to a horizon of at most two steps. This is a heuristic, not measured current coverage.
        est_loss=(1-last_cov)*min(age+1,age+rem)/last_match_age
        if est_loss>=P['risk']:due=True
    return bool(due),bool(due)

class Clip:
 def __init__(self,f):
    self.name=f.stem
    with np.load(f) as z:d={k:z[k] for k in ['native_pose','gt_pose','match_pose','ids','ok','depth_rel','coverage','commit','source_frames']}
    self.c=d['commit'];self.i=d['ids'];self.ok=d['ok'];self.dep=d['depth_rel'];self.cov=d['coverage'];self.stride=math.ceil(int(d['source_frames'])/320)
    p=d['native_pose'];g=d['gt_pose'];self.n=len(p)
    self.m=np.where(self.ok[:,:,None,None],d['match_pose'],p[:,None,:,:]);self.m[:,0]=p
    s,R,t=_alignment(p,g);r=_rotation(self.m); rg=_rotation(g)
    self.a=np.sum((s*self.m[:,:,:3,3]@R.T+t-g[:,None,:3,3])**2,axis=-1)
    R0=np.swapaxes(r[:-1],-1,-2)[:,:,None]; qgt=np.swapaxes(rg[:-1],-1,-2)@rg[1:]
    rr=np.swapaxes(qgt,-1,-2)[:,None,None]@R0@r[1:,None]
    skew=np.stack([rr[...,2,1]-rr[...,1,2],rr[...,0,2]-rr[...,2,0],rr[...,1,0]-rr[...,0,1]],-1)
    self.rr=np.rad2deg(np.arctan2(np.linalg.norm(skew,axis=-1),np.trace(rr,axis1=-2,axis2=-1)-1))**2
    delta=self.m[1:,None,:,:3,3]-self.m[:-1,:,None,:3,3]
    gt_vel=(np.swapaxes(rg[:-1],-1,-2)@np.diff(g[:,:3,3],axis=0)[...,None])[...,0]
    self.tr=np.sum((s*(R0@delta[...,None])[...,0]-gt_vel[:,None,None])**2,axis=-1)
 def run(self,P):
    n=self.n;j=np.zeros(n,int);a=self.i[0];prev=1.;pa=0;fail=0
    for k in range(1,n):
      raw=int(self.i[k]);h=raw-a
      full,up=decide(P,raw,self.c[k],a,prev,pa,self.stride)
      if not full:
        assert h<self.ok.shape[1]
        if self.ok[k,h]:j[k]=h;prev=self.cov[k,h];pa=h
        else:up=True;fail+=1
      if up:a=raw;pa=0;prev=1.
    i=np.arange(n);k=i[:-1];rr=(k,j[:-1],j[1:])
    return np.array([np.sqrt(self.a[i,j].mean()),np.sqrt(self.tr[rr].mean()),np.sqrt(self.rr[rr].mean()),100*np.where(j,self.dep[i,j],0).mean(),(j==0).sum(),fail])
def candidate():
 yield {'family':'fixed'}
 for family in ('phase','age'):
  for period in [3,4,5,6,8]:
   for minage in ([1,2,3] if family=='phase' else [1]):
    for merge in (0,1,2):
     for risk in [0,.025,.045,.065,.09,.14]:
      yield dict(family=family,period=period,minage=minage,merge=merge,risk=risk)
def get(r,b):
 ratio=r[:,:3]/b[:,:3];dep=r[:,3]-b[:,3]; native=r[:,4]/b[:,4]
 return dict(ate=float(ratio[:,0].mean()),tr=float(ratio[:,1].mean()),rot=float(ratio[:,2].mean()),depth=float(dep.mean()),peakate=float(ratio[:,0].max()),peakdepth=float(dep.max()),native=float(native.mean()))
def select(clips):
 b=np.stack([z.run({'family':'fixed'}) for z in clips]); allrows=[]
 for p in candidate():
  x=np.stack([z.run(p) for z in clips]);q=get(x,b)
  valid=(q['ate']<=1.02 and q['tr']<=1.05 and q['rot']<=1.05 and q['depth']<=.12 and q['peakate']<=1.15 and q['peakdepth']<=.50)
  # All selection quantities are computed on discovery only; favor fewer calls, 
  # break near ties with trajectory and depth quality and lower rule complexity.
  obj=q['native']+.45*max(0.,q['ate']-.94)+.09*max(0.,q['depth']+.1)
  allrows.append(dict(params=p,fit=q,valid=bool(valid),objective=float(obj)))
 clock=min([x for x in allrows if x['valid'] and not x['params'].get('risk')],key=lambda x:x['objective'])
 guarded=min([x for x in allrows if x['valid'] and x['params'].get('risk')],key=lambda x:x['objective'],default=None)
 best=min([x for x in [clock,guarded] if x is not None],key=lambda x:x['objective'])
 return dict(params=best['params'],clock_params=clock['params'],guarded_params=guarded['params'] if guarded else None,fit=best['fit'],fit_clock=clock['fit'],fit_guarded=guarded['fit'] if guarded else None,discovery=[z.name for z in clips],rule='mean clipped ATE <=1.02/tr,rot<=1.05, depth delta <=0.12pp, worst clip ATE<=1.15, depth<=0.50pp; min mean native ratio +.45*max(meanATEratio-.94,0)+.09*max(meanDepthDelta+.1,0); no holdout metrics used'),allrows
def main():
 fs=sorted(TABLES.glob('*.npz'));dc=[Clip(f) for f in fs if f.stem.startswith(DISCOVERY)];assert len(dc)==6
 res,grid=select(dc); fn=OUT/'route_selected.json';old=json.loads(fn.read_text()) if fn.exists() else None
 if old is not None:assert old==res, 'selection changed after freeze'
 fn.write_text(json.dumps(res,indent=2));(OUT/'route_grid.json').write_text(json.dumps(grid));print(res,flush=True)
 # Only inspect other videos after selection freeze.
 rows=[]
 for clip in dc+[Clip(f) for f in fs if not f.stem.startswith(DISCOVERY)]:
  for label,p in [('fixed',{'family':'fixed'}),('clock',res['clock_params']),('guarded',res['guarded_params']),('selected',res['params']),('guard_off',{**res['params'],'risk':0})]:
   if not p:continue
   y=clip.run(p);rows.append(dict(clip=clip.name,split='discovery' if clip in dc else 'heldout',policy=label,ate=y[0],tr=y[1],rot=y[2],depth=y[3],native=int(y[4]),fallback=int(y[5])))
 with (OUT/'route_original.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print('heldout:')
 for label in ['clock','guarded','selected']:
  b=[x for x in rows if x['split']=='heldout' and x['policy']=='fixed'];r=[x for x in rows if x['split']=='heldout' and x['policy']==label]
  if r:print(label,get(*[np.array([[x[k] for k in ('ate','tr','rot','depth','native','fallback')] for x in a]) for a in [r,b]]))
if __name__=='__main__':main()
