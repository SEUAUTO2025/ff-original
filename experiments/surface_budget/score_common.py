"""Independent scoring. No labels in policy processes. Scored samples: native (x,y)=(4+8i,4+8j)."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
BASE=Path(__file__).resolve().parents[2];OUT=BASE/'outputs/surface_budget'
sys.path.insert(0,str(BASE/'experiments/lingbot_motion_pilot'));from data_geometry import open_sequence
def value(a,*ks,default=None):
 for k in ks:
  if k in a:return a[k]
 return default
def raster(v):
 v=np.asarray(v).squeeze()
 if v.shape[-2:]==(36,64):return v
 if v.shape[-2:]==(288,512):return v[...,4::8,4::8]
 raise ValueError('unknown raster phase/shape '+str(v.shape))
def array(x):return np.asarray(x,dtype=float)
def pose_err(P,G):
 P=array(P);G=array(G);X=P[:,:3,3];Y=G[:,:3,3];a=X-X.mean(0);b=Y-Y.mean(0)
 u,d,vt=np.linalg.svd(b.T@a);sg=np.array([1.,1.,np.sign(np.linalg.det(u@vt))]);Q=(u*sg)@vt
 scale=(d@sg)/max(1e-12,(a*a).sum());err=scale*a@Q.T-b
 angles=R.from_matrix(P[:,:3,:3]);gt=R.from_matrix(G[:,:3,:3])
 step=lambda r:r[:-1].inv()*r[1:]
 return float(np.sqrt((err**2).sum(1).mean())),float(np.square(np.rad2deg((step(angles).inv()*step(gt)).magnitude())).mean()**.5)
def pose_gate(P,G,key,scale,warmP=None,warmG=None):
 good=np.zeros(len(P),bool); rot=np.zeros(len(P));terr=rot.copy();pi=warmP;gi=warmG
 for n,(p,g,k) in enumerate(zip(P,G,key)):
  if k:pi=p;gi=g
  if pi is None:rot[n]=terr[n]=np.nan;continue
  A=np.linalg.inv(pi)@p;B=np.linalg.inv(gi)@g
  rot[n]=np.degrees((R.from_matrix(A[:3,:3]).inv()*R.from_matrix(B[:3,:3])).magnitude())
  terr[n]=np.linalg.norm(scale*A[:3,3]-B[:3,3]);good[n]=rot[n]<=1. and terr[n]<=.05
 return good,rot,terr
def read(p):
 with np.load(p,allow_pickle=False) as a:return dict(a)
def safe(x):return None if not np.isfinite(x) else float(x)
def load_gt(s,st):
 files=list((OUT/'geometry').glob('*.npz'));choices=[p for p in files if s in str(p) and str(st) in p.stem.split('_')]
 if not choices:choices=[p for p in files if s in str(p) and int(read(p)['ids'][0])==st+16]
 if len(choices)!=1: raise RuntimeError((s,st,choices,files))
 return read(choices[0])
def score(path,ref,gt,scene,start):
 a=read(path);ids=np.asarray(a['ids']).reshape(-1);sel=np.searchsorted(gt['ids'],ids);np.testing.assert_array_equal(gt['ids'][sel],ids)
 depth=raster(value(a,'z','depth'));d=raster(gt['depth'])[sel];mask=raster(gt['mask'])[sel]
 key=np.asarray(gt['key'])[sel].reshape(-1).astype(bool); pred=ref
 # Common scale for every candidate from the frozen full policy on ONE warm native key.
 seq=open_sequence('7scenes/'+scene);wid=int(np.asarray(pred['warm_id']).reshape(-1)[-1]);wz=raster(pred['warm_z']);wg=seq.frame(wid).depth[4::8,4::8]
 v=np.isfinite(wz)&(wz>0)&(wg>0);scale=float(np.median(wg[v]/wz[v]))
 if depth.shape!=d.shape:raise ValueError((depth.shape,d.shape))
 conf=value(a,'support','conf','confidence')
 supp=np.isfinite(depth)&(depth>0)
 if conf is not None:supp &= raster(conf)>0
 tracked=np.asarray(value(a,'tracked',default=np.zeros(len(ids),bool))).astype(bool).reshape(-1)&~key
 sec=np.asarray(value(a,'sec','times_s','time_s')).reshape(-1)
 P=value(a,'pose','poses','poses_c2w');G=seq.poses[ids]
 warmP=value(a,'warm_pose');wf=path.parent/'warm.npz'
 if warmP is None and wf.exists():
  replay=read(wf)
  if int(replay['warm_id'])==wid and np.array_equal(replay['warm_z'],a['warm_z']):
   warmP=value(replay,'warm_pose')
 good,ang,dist=pose_gate(P,G,key,scale,warmP,seq.poses[wid])
 z=np.asarray(depth)*scale;valid=(d>0)&np.isfinite(d)
 roi=raster(a['roi']) if 'roi'in a else np.zeros_like(d,dtype=bool)
 res={}
 for subset,frames in [('all',~key),('tracked',tracked),('good_tracked',tracked&good)]:
  for area,reg in [('new',mask==2),('seen',mask==1),('all',valid)]:
   m=valid&reg&frames[:,None,None];ok=m&supp
   if not m.any():continue
   q=abs(z-d)/np.maximum(d,1e-9)
   # 5cm camera-axis depth error, penalizes missing support; explicitly not point-cloud F1.
   res[subset+'_'+area]=dict(rays=int(m.sum()),support_pct=100*ok.sum()/m.sum(),within5cm_pct=100*(ok&(abs(z-d)<=.05)).sum()/m.sum(),absrel_supported_pct=safe(100*q[ok].mean()) if ok.any() else None,roi_hits_pct=100*roi[m].astype(bool).mean())
 ate,rpe=pose_err(P,G)
 return dict(file=str(path.relative_to(OUT)),scene=scene,start=start,frames=len(ids),ordinary=int((~key).sum()),tracked=int(tracked.sum()),roi_calls=int(roi.reshape(len(ids),-1).any(1).sum()),metric_scale=scale,good_tracked=int((good&tracked).sum()),gate_evaluable=int((tracked&np.isfinite(ang)).sum()),fps=1/float(sec.mean()),p95_ms=1000*float(np.percentile(sec,95)),ate_m=ate,rpe_deg=rpe,depth=res)
def render(rows,model):
 dest=OUT/model;dest.mkdir(exist_ok=True)
 (dest/'comparison.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
 lines=['# '+model+' 区域分配结果','','下表位置误差为整段 ATE；新表面指标只算普通帧，深度与彩色相机对齐，用完整模型的预热关键帧统一定尺度。有效支持且深度误差在 5 cm 内的比例以全部 GT 新表面射线作分母，未覆盖也算失败；这是射线深度指标，不是融合点云 F1。','','|场景|方法|FPS|P95 ms|ATE cm|跟踪且位姿合格 / 跟踪|新表面支持 %|新表面 5cm %|已知表面 5cm %|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
 for r in rows:
  d=r['depth'];n=d.get('all_new',{});o=d.get('all_seen',{});m=Path(r['file']).stem
  lines.append(f"|{r['scene']}|{m}|{r['fps']:.1f}|{r['p95_ms']:.1f}|{r['ate_m']*100:.2f}|{r['good_tracked']}/{r['gate_evaluable']}|{n.get('support_pct',0):.1f}|{n.get('within5cm_pct',0):.2f}|{o.get('within5cm_pct',0):.2f}|")
 (dest/'comparison.md').write_text('\n'.join(lines)+'\n')
