"""GT-only evaluation of whether a current RGB ray observes a surface visible in any earlier full/committed camera.
Never pass these masks to regional policy. 0=unknown/ambiguous, 1=previously seen, 2=new vs all known reference views."""
from pathlib import Path
import json
import numpy as np
from geometry_select import open_sequence,OUT,WARM,N,T,key
Y,X=np.mgrid[4:288:8,4:512:8];Y=Y.astype(int);X=X.astype(int)
def visibility(xyz,valid,K,ref_from_cur,rd,abs_tol=.03,rel_tol=.015):
 h,w=rd.shape;P=xyz@ref_from_cur[:3,:3].T+ref_from_cur[:3,3]
 z=P[...,2];uvw=P@K.T;u=uvw[...,0]/np.maximum(z,1e-6);v=uvw[...,1]/np.maximum(z,1e-6)
 # 1-pixel FOV indeterminate band; definite offscreen or behind reference means this reference cannot see it.
 far=(z<=-0.02)|((z>0.02)&((u< -1)|(u>w)|(v< -1)|(v>h)))
 interior=(z>.02)&(u>=1)&(u<w-2)&(v>=1)&(v<h-2)
 ui=np.clip(np.rint(u).astype(int),1,w-2);vi=np.clip(np.rint(v).astype(int),1,h-2)
 depths=np.stack([rd[vi+b,ui+a] for b in (-1,0,1) for a in (-1,0,1)],axis=-1)
 positive=depths>0
 near=np.where(positive,depths,np.inf).min(-1);back=depths.max(-1)
 tol=abs_tol+rel_tol*np.maximum(z,0)
 # More than two samples, consistent local neighborhood: avoid spurious occlusion near depth discontinuities.
 consistent=(positive.sum(-1)>=3)&((back-near)<2*tol)
 same=(z>=near-tol)&(z<=back+tol)
 seen=valid&interior&consistent&same
 occluded=valid&interior&consistent&(z>back+tol)
 return seen,valid&far,occluded
def labels(seq,st):
 refs=[];grp={k:[] for k in ['depth','mask','last_mask','cause','ids','key','K','c2w','n_refs']}
 for j in range(T):
  i=st+j;g=seq.frame(i);use=key(j)
  if j>=WARM:
   d=g.depth[Y,X];valid=d>0;uv=np.stack((X,Y,np.ones_like(X)),axis=-1);xyz=(uv@np.linalg.inv(g.K).T)*d[...,None]
   anyseen=np.zeros_like(valid);allnot=valid.copy();allfov=valid.copy();alloccluded=valid.copy()
   for ri,rd,rk,invpose in refs:
    seen,off,occ=visibility(xyz,valid,rk,invpose@g.c2w,rd)
    anyseen|=seen;allnot&=(off|occ);allfov&=off;alloccluded&=occ
   last=np.where(seen,1,np.where(off|occ,2,0))
   m=np.where(anyseen,1,np.where(allnot,2,0))
   cause=np.where(m!=2,0,np.where(allfov,1,np.where(alloccluded,2,3))) # 1 all offscreen, 2 occluded, 3 mixed
   for k,val in dict(depth=d,mask=m.astype('uint8'),last_mask=last.astype('uint8'),cause=cause.astype('uint8'),ids=i,key=use,K=g.K,c2w=g.c2w,n_refs=len(refs)).items():grp[k].append(val)
  if use:refs.append((i,g.depth,g.K,np.linalg.inv(g.c2w)))
 return {**{k:np.stack(v) for k,v in grp.items()},'x':X,'y':Y}
def main():
 chosen=json.loads((OUT/'selection.json').read_text())['chosen'];rows=[]
 for c in chosen:
  s,st=c['scene'],c['start'];seq=open_sequence('7scenes/'+s);a=labels(seq,st)
  dest=OUT/f'{s}_{st}.npz';np.savez_compressed(dest,**a)
  valid=(a['depth']>0)&(~a['key'][:,None,None]);label=a['mask'];new=valid&(label==2)
  counts=[int(np.count_nonzero(valid&(label==i))) for i in range(3)]
  assert sum(counts)==int(valid.sum()) and not np.any((a['depth']==0)&(label!=0))
  frame_valid=np.sum(valid,axis=(1,2));f=(new.sum((1,2))/np.maximum(1,frame_valid))[~a['key']]
  rows.append(dict(scene=s,start=st,geometry_file=dest.name,ordinary=int((~a['key']).sum()),valid_rgbd=int(valid.sum()),seen=counts[1],new=counts[2],ambiguous=counts[0],new_pct_of_valid=100*counts[2]/valid.sum(),valid_depth_pct=100*float(valid.sum())/((~a['key']).sum()*X.size),new_median_pct=100*float(np.median(f)),new_p90_pct=100*float(np.quantile(f,.90)),new_wrt_last_pct_of_valid=100*float((valid&(a['last_mask']==2)).sum())/valid.sum(),seen_pct_of_valid=100*counts[1]/valid.sum(),known_pct_of_valid=100*(counts[1]+counts[2])/valid.sum()))
  (OUT/'visibility.json').write_text(json.dumps(rows,indent=2));print(rows[-1],flush=True)
if __name__=='__main__':main()
