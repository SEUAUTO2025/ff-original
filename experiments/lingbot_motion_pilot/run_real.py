"""Real-RGBD paired intervention, diagnostic use of ground-truth motion and visibility."""
import argparse,csv,json,pickle,sys,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
from scipy.spatial.transform import Rotation
def clip_pose_metrics(pl,truth):
 p,g=np.asarray(pl,dtype=float),np.asarray(truth,dtype=float);a=p[:,:3,3]-p[:,:3,3].mean(0);b=g[:,:3,3]-g[:,:3,3].mean(0)
 u,d,vt=np.linalg.svd(b.T@a);sg=np.array([1.,1.,np.sign(np.linalg.det(u@vt))]);Q=(u*sg)@vt
 scale=(d@sg)/max(1e-15,(a*a).sum());diff=scale*(a@Q.T)-b
 def steps(z):
  r=Rotation.from_matrix(z[:,:3,:3]);return r[:-1].inv()*r[1:]
 angles=np.rad2deg((steps(g).inv()*steps(p)).magnitude())
 return dict(ate_m=float(np.mean((diff**2).sum(1))**.5),rpe_rotation_deg=float(np.mean(angles**2)**.5))
from data_geometry import open_sequence
from model_probe import load_probe_model,Probe
from motion_fit import warp_plan,MotionRegressor
TRAIN=['office','heads','stairs']
TEST=['chess_seq-03','fire_seq-03','pumpkin_seq-07','redkitchen_seq-03']
MODES=['native','existing','warp','base','generic','motion','flip','axis_swap']
HW=(288,512)
def cpu(x):return x.detach().float().cpu().numpy()
def arr(d,k):return cpu(d[k]).squeeze()
def emit(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False));t.replace(p)
def csvout(p,rows):
 if not rows:return
 t=p.with_suffix('.tmp')
 with t.open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 t.replace(p)
def patch(x,hw):return cpu(x[5:]).reshape(*hw,-1)
def get_anchor(rec,pred,g):
 depth=arr(pred,'depth')
 z=g.depth[::4,::4];d=depth[::4,::4];v=(z>0)&np.isfinite(z)&(d>0)&np.isfinite(d)
 if v.sum()<100:raise ValueError('too few pixels to fix scale')
 return dict(rec=rec,geom=g,entry=patch(rec.entry,rec.hw),upd=patch(rec.exit-rec.entry,rec.hw),scale=float(np.median(z[v]/d[v])),dscale=float(np.median(z[v])))
def obs(pred,g,scale):
 pose=arr(pred,'poses_c2w').reshape(4,4);z=arr(pred,'depth')[::4,::4]*scale
 d=g.depth[::4,::4];ok=(d>0)&np.isfinite(d);v=ok&(z>0)&np.isfinite(z)
 assert v.sum()>100 and v.mean()>.95*ok.mean()
 return pose,float(np.mean(np.abs(z[v]-d[v])/d[v]))
def ordered_group(T):
 A=np.eye(4);A[:3,:3]=[[0,1,0],[0,0,1],[1,0,0]]
 return A@T@A.T
def run_clip(model,seqname,start,n,reg,calibration,rows,clips,rng,out):
 seq=open_sequence('7scenes/'+seqname)
 poses=defaultdict(list);truth=[]; anchor=None;last_key=None
 with Probe(model) as p:
  for j in range(n+8):
   i=start+j; path=model.prepare(str(seq.images[i])).to(model.device)
   key=j<8 or (j-7)%6==0
   rec,pred=p.teacher(path,persistent=key)
   if j<7:continue
   g=seq.frame(i,hw=HW)
   if key:
    refread,_=p.teacher(path,persistent=False)
    anchor=get_anchor(refread,pred,g);anchor['commit_rec']=rec;last_key=i
    if calibration:continue
    pose,rel=obs(pred,g,anchor['scale']);truth.append(g.c2w)
    for m in MODES:
     poses[m].append(pose)
     rows.append(dict(scene=seqname,start=start,frame=i,anchor=i,method=m,ordinary=0,visible=None,feature_mse=None,absrel=rel))
    continue
   T=np.linalg.inv(g.c2w)@anchor['geom'].c2w
   plan=warp_plan(anchor['geom'].depth,anchor['geom'].K,g.K,T,rec.hw,depth_cur=g.depth,image_hw=HW)
   v=np.asarray(plan.mask).reshape(rec.hw); hw=rec.hw
   if v.sum()<8:raise ValueError(f'insufficient visibility {seqname}:{i} {v.mean()}')
   w=plan.apply(anchor['upd']).reshape(*hw,-1)
   e=patch(rec.entry,hw)-plan.apply(anchor['entry']).reshape(*hw,-1)
   y=patch(rec.exit-rec.entry,hw)
   if calibration:
    reg.update(w,e,y-w,v,T,anchor['dscale'],rng=rng)
    continue
   truth.append(g.c2w); old=p.generic(anchor['commit_rec'],rec); baseline_y=patch(old-rec.entry,hw)
   for m in MODES:
    if m=='native':h=pred;yp=y
    elif m=='existing':h=p.inject(path,old);yp=baseline_y
    else:
     yp=w if m=='warp' else w+reg.predict(w,e,ordered_group(T) if m=='axis_swap' else T,anchor['dscale'],mode='motion' if m=='axis_swap' else m)
     yp=np.asarray(yp).reshape(*hw,-1)
     z=np.where(v[...,None],yp,baseline_y)
     repl=old.clone()
     repl[5:]=rec.entry[5:]+torch.as_tensor(z.reshape(-1,z.shape[-1]),device=old.device,dtype=old.dtype)
     h=p.inject(path,repl)
    pose,rel=obs(h,g,anchor['scale'])
    poses[m].append(pose)
    rows.append(dict(scene=seqname,start=start,frame=i,anchor=last_key,method=m,ordinary=1,visible=float(v.mean()),feature_mse=float(np.mean((yp[v]-y[v])**2)),absrel=rel))
 if not calibration:
  raw=out/'poses';raw.mkdir(exist_ok=True)
  np.savez_compressed(raw/f'{seqname}_{start}.npz',gt=np.asarray(truth),frame_ids=np.arange(start+7,start+8+n),**{k:np.asarray(v) for k,v in poses.items()})
  for m,pl in poses.items():
   a=clip_pose_metrics(pl,truth);sub=[r for r in rows if r['scene']==seqname and r['start']==start and r['method']==m and r['ordinary']]
   clips.append(dict(scene=seqname,start=start,method=m,frames=len(pl),reads=len(sub),ate_m=a['ate_m'],rpe_deg=a['rpe_rotation_deg'],absrel_pct=float(np.mean([r['absrel'] for r in sub])*100),feature_mse=float(np.mean([r['feature_mse'] for r in sub])),visibility=float(np.mean([r['visible'] for r in sub]))))
def report(out,clips,rows,done):
 modes={}
 for m in MODES:
  s=[c for c in clips if c['method']==m]
  if s:modes[m]={k:float(np.mean([c[k] for c in s])) for k in ('ate_m','rpe_deg','absrel_pct','feature_mse','visibility')}
 csvout(out/'frames.csv',rows);csvout(out/'clips.csv',clips)
 emit(out/'summary.json',dict(done=done,clips=len(clips)//len(MODES),methods=modes))
 lines=['# LingBot 运动响应：7Scenes 配对诊断','',f'已评分 {len(clips)//len(MODES)} 段。真实位姿与 RGB 注册深度用于重投影和可见性；不代表部署性能。每段先 8 帧初始化，此后每 6 帧完整写入；普通帧共享同一个完整历史。固定输出大小 512×288，成对替换第 5–10 组层（从 0 开始）的空间 token；覆盖外及特殊 token 保持既有差分路径。投影参考特征在完整关键帧写入后，按只读方式重新读取一次，使参考和目标共用相同历史（额外计算只用于诊断）。','', 'ATE 与旋转 RPE 含完整关键帧及普通帧；深度 AbsRel 仅普通帧，用最近一次完整关键帧的预测 / GT 对应关系统一尺度。按片段等权。','', '| 方法 | ATE (m) ↓ | 相邻旋转 RPE (°) ↓ | 深度 AbsRel (%) ↓ | 共视 patch 更新 MSE ↓ |','|---|---:|---:|---:|---:|']
 for m,x in modes.items():
  lines.append(f"| {m} | {x['ate_m']:.5f} | {x['rpe_deg']:.4f} | {x['absrel_pct']:.3f} | {x['feature_mse']:.5f} |")
 (out/'report.md').write_text('\n'.join(lines)+'\n')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=ROOT/'outputs/lingbot_motion_pilot');ap.add_argument('--small',action='store_true');args=ap.parse_args()
 out=args.out;out.mkdir(exist_ok=True,parents=True);rng=np.random.default_rng(73)
 train=TRAIN;test=TEST
 starts_train=[24,132,260] if not args.small else [24];starts_test=[40,176] if not args.small else [40]
 n=36 if not args.small else 12
 emit(out/'protocol.json',dict(train=train,test=test,train_starts=starts_train,test_starts=starts_test,ordinary_and_key_after_prefix=n,seed=73,stage_pair=[5,10],gt_geometry=True,scale='RGB metric depth median ratio on latest exact keyframe',key_interval=6,negative_control='same pixel warp and mask; flip twist or cyclically permute its xyz axes',motion_unit='reference-depth units',input_resolution=[512,288]))
 print('loading model',flush=True);torch.set_num_threads(2);model=load_probe_model();reg=MotionRegressor(channels=1024)
 rows=[];clips=[];cache=out/'calibrated.pkl'
 if cache.is_file():
  with cache.open('rb') as f:reg=pickle.load(f)
 else:
  for s in train:
   for st in starts_train:
    run_clip(model,s,st,n,reg,True,rows,clips,rng,out); print('fit',s,st,flush=True)
  reg.finalize()
  with (out/'calibrated.tmp').open('wb') as f:pickle.dump(reg,f)
  (out/'calibrated.tmp').replace(cache)
 for s in test:
  for st in starts_test:
   run_clip(model,s,st,n,reg,False,rows,clips,rng,out);report(out,clips,rows,False);print('scored',s,st,flush=True)
 report(out,clips,rows,True)
if __name__=='__main__':main()
