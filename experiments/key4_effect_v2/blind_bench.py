"""Online LingBot timings, same real immutable commit stream for all decision policies."""
import json, math, os, sys, time
from pathlib import Path
import numpy as np, torch, cv2
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'experiments/surface_budget'))
sys.path.insert(0,str(root/'experiments/key4_refresh_value'))
from time_policy import gpu_processes
from metrics import teacher_scale, summarize_pose
from PIL import Image
sys.path.insert(0,str(root/"experiments/key4_effect_round"))
from imitate import basis,prepare
from fastthumb import thumbnail
from train_controller import Controller
import hashlib
from ling_exp import Regional
from lingbot_map2.aggregator.stream import Stream
from lingbot_map2.utils.load_fn import uniform_keyframe_ids
import tracking

def dump(path,body):
 path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
 tmp=path.with_suffix('.partial.json');tmp.write_text(json.dumps(body,allow_nan=False,indent=1));tmp.replace(path)
def check_gpu():
 p=gpu_processes()
 if p is None or not p or any(int(x.split(',')[0])!=os.getpid() for x in p):raise RuntimeError('Nonexclusive timing: '+str(p))
 return p

@torch.inference_mode()
def run_clip(model,manifest,start,length,pairs_path,result_path,config_blob):
 m=json.loads(Path(manifest).read_text());result_path=Path(result_path)
 ids=np.arange(start,start+length);assert start>=7 and (start-7)%4==0
 com=set(uniform_keyframe_ids(m['frames'],prefix=8));stride=math.ceil(m['frames']/320)
 frames={int(i):model.prepare(m['images'][int(i)]).to(model.device) for i in range(int(ids[-1])+1) if i>=start or i in com}
 gt=np.load(m['gt'])[ids]
 with np.load(pairs_path) as z:pairs={k:z[k] for k in z.files}
 if str(pairs['frame_list_sha256'])!=m['frame_list_sha256'] or not np.array_equal(pairs['ids'],ids):raise ValueError('pair table mismatch')
 coverage=None;splat=tracking.splat
 def capture(*args,**kwargs):
  nonlocal coverage
  ret=splat(*args,**kwargs);coverage=ret[2];return ret
 tracking.splat=capture
 seedorder=['fixed','v1','age4','v2']; idxoff={'kitti':0,'7scenes':1,'vbr':2}[m['dataset']]
 forward=seedorder[idxoff:]+seedorder[:idxoff];order=forward+forward[::-1]
 controller=Controller.load();
 cfbase=root/'outputs/key4_effect_v2/controller';frozen_sha=hashlib.sha256((cfbase/'ensemble.npz').read_bytes()+(cfbase/'frozen.json').read_bytes()).hexdigest()
 confs=config_blob
 coeff_path=root/'outputs/key4_effect_round/imitation/frozen_fit.npz'
 with np.load(coeff_path) as ar:mu,sd,qt,w=(ar[k] for k in ('mu','sd','qt','w'))
 cut=float(config_blob['threshold'])
 # Predecode all PIL inputs for both paths; no cheap feature (incl grayscale resize) is precomputed for live policy.
 # Native network inputs above are separately preprocessed on GPU, common to both methods.
 raw={}
 for i in ids:
  with Image.open(m['images'][int(i)]) as im:raw[int(i)]=im.copy()
 def cheap(i):
  return np.array(raw[int(i)].convert('L').resize((32,18),Image.Resampling.BILINEAR),float)/255
 for i in ids:
  orig=cheap(int(i));fast=thumbnail(raw[int(i)])
  if not np.array_equal(orig,fast):
   raise ValueError(('non-bit-exact native thumbnail',m['scene'],int(i),np.max(np.abs(orig-fast))))
 def current(x0,x1,x2,age,commit_stride,raw_id,prev_cov):
  # x0=current 32x18 image, x1=most recent anchor, x2=prior observed image.
  diff=x0-x1;last=x2-x1
  contrast=(2*np.mean((x0-x0.mean())*(x1-x1.mean()))+.0009)/(x0.var()+x1.var()+.0009)
  vec=np.array([age/4,min((8-raw_id)%commit_stride,12)/6,float((raw_id-7)%4==0),
     1-prev_cov if age>1 else 0.,abs(diff).mean(),abs(diff-diff.mean()).mean(),1-contrast,np.quantile(abs(diff),.85),
     abs(last).mean(),abs(x0-x2).mean()])
  return vec
 # True offline route is used solely for validating measured actions AFTER inference.
 # Teacher uses counterfactual coverage for prior match; with rolling anchors it is exactly observed cov.
 def offline_expected(policy):
  clip=prepare(Path(pairs_path));pr=basis(clip.X,mu,sd,qt)@w;prmu,prdev=controller.stats(clip.X);a=0;hs=['initial']
  for j in range(1,len(ids)):
   h=j-a
   if policy=='age4':doit=clip.c[j] or h>=4
   elif policy=='v1': doit=clip.c[j] or h>=9 or pr[j,h]>=cut
   else:doit=clip.c[j] or h>=controller.con['maxage'] or prmu[j,h]-controller.con['cut']>=(-1 if (ids[j]-7)%4==0 else 1)*controller.con['consensus']*prdev[j,h]
   if doit:a=j;hs.append('native')
   elif clip.ok[j,h]:hs.append('match')
   else:a=j;hs.append('fallback')
  return hs

 runs=[];traces={}
 def one(pol,rep,N,record):
  nonlocal coverage
  if record:check_gpu()
  cv2.setRNGSeed(42);torch.manual_seed(42)
  s=Regional(model,'matching');model._stream=s
  dts=[];poses=[];actions=[];refs=[];covers=[];depth_samples=[];depth_intrinsics=[]
  try:
   for i in sorted(x for x in com if x<start):Stream.online(s,frames[i],persistent=True)
   prev_cov=1.;prev_age=0; anchor_gray=prev_gray=None
   for j,idx in enumerate(ids[:N]):
    i=int(idx);f=frames[i];commit=i in com;s.rid=i
    torch.cuda.synchronize();t=time.perf_counter()
    a=int(s.anchor_id);age=i-a;reg=i<8 or (i-7)%4==0
    if pol in ('v1','v2'):u=thumbnail(raw[int(i)])
    if j==0:full,prom=True,True
    elif pol=='fixed':full,prom=commit or reg,reg
    elif pol=='age4':full=prom=commit or age>=4
    else:
     # The one-step decision cannot use teacher, GT, current full inference or future images.
     if pol=='v1':
      full=bool(commit or age>=9 or basis(current(u,anchor_gray,prev_gray,age,stride,i,prev_cov),mu,sd,qt)@w>=cut)
     elif commit or age>=controller.con['maxage']:full=True
     else:full,_=controller.decide(i,commit,a,stride,current(u,anchor_gray,prev_gray,age,stride,i,prev_cov))
     prom=full
    if full:
     p=Stream.online(s,f,persistent=commit)
     if prom:
      s.anchor_update(model.prepare(f),p);prev_cov=1.;prev_age=0
     kind=('commit_refresh' if prom else 'commit') if commit else 'scheduled'
    else:
     assert not commit and not prom
     coverage=None;p=s.online(f,persistent=False)
     if s.tracked:
      assert coverage is not None and coverage>=.80
      prev_cov=float(coverage);prev_age=age;kind='match'
     else:
      assert s.anchor_id==i
      prev_cov=1.;prev_age=0;kind='fallback'
    if pol in ('v1','v2'):
     if prom or kind=='fallback':anchor_gray=u
     prev_gray=u
    torch.cuda.synchronize();dts.append(time.perf_counter()-t)
    if record and m['scene']=='office' and rep < len(forward):
     depth2d=p['depth'][-1].float().reshape(288,512)
     depth_samples.append(depth2d[4::8,4::8].cpu().numpy().copy())
     depth_intrinsics.append(p['intrinsics'][-1].float().reshape(3,3).cpu().numpy().copy())
    poses.append(p['poses_c2w'][-1].detach().cpu().numpy().copy().reshape(4,4))
    refs.append(a);actions.append(kind);covers.append(prev_cov);del p
   assert s._count==sum(x<=ids[N-1] for x in com)
  finally:s.close()
  if not record:return
  procs=check_gpu()
  dt=np.array(dts);P=np.array(poses);actions=np.array(actions);refs=np.array(refs);age=ids-refs
  tracked=actions=='match';fail=actions=='fallback';j=np.arange(N)
  assert np.all(age[tracked|fail]<pairs['ok'].shape[1]),'new policy age outside archive'
  exp=pairs['native_pose'].copy();exp[tracked]=pairs['match_pose'][j[tracked],age[tracked]]
  assert np.all(pairs['ok'][j[tracked],age[tracked]]) and not np.any(pairs['ok'][j[fail],age[fail]])
  err=float(np.max(np.abs(P-exp)));assert err<=1e-4, f'pose archive mismatch: {err}'
  depths=np.zeros(N);depths[tracked]=pairs['depth_rel'][j[tracked],age[tracked]]
  if pol in ('v1','v2','age4'):
   actual=['initial']+[str(q) if q in ('match','fallback') else 'native' for q in actions[1:]]
   expected=offline_expected(pol)
   assert actual==expected, [(int(ids[ix]),x,y) for ix,(x,y) in enumerate(zip(actual,expected)) if x!=y]
  row=summarize_pose(P,gt,teacher_scale(pairs['native_pose'],gt),native_poses=pairs['native_pose'])
  row.update(policy=pol,rep=rep,fps=float(1/dt[1:].mean()),p95_ms=float(np.quantile(dt[1:],.95)*1000),
        native=int((~tracked).sum()),native_timed=int((~tracked[1:]).sum()),paid=int(np.isin(actions[1:],['scheduled','fallback']).sum()),
        failed=int(fail.sum()),routed_matches=int(tracked.sum()),depth_vs_native_pct=float(depths.mean()*100),
        pairs_pose_max_abs=err,pairs_agree=True,gpu_processes=procs)
  if depth_samples:
   traces[str(rep)+'_depth']=np.stack(depth_samples)
   traces[str(rep)+'_intrinsics']=np.stack(depth_intrinsics)
   traces['depth_uv_model_x']=np.arange(4,512,8);traces['depth_uv_model_y']=np.arange(4,288,8)
  runs.append(row);traces[str(rep)+'_dt']=dt;traces[str(rep)+'_poses']=P;traces[str(rep)+'_kind']=actions;traces[str(rep)+'_ref']=refs;traces[str(rep)+'_last_coverage']=covers
  print(m['scene'],start,rep,pol,'fps',round(row['fps'],2),'paid',row['paid'],'ATE',round(row['ate_common_m'],4),flush=True)
 try:
  for pol in dict.fromkeys(order):one(pol,-1,min(16,length),False)
  for rep,pol in enumerate(order):one(pol,rep,length,True)
 finally:tracking.splat=splat
 for idx,pol in enumerate(forward):
  mirror=len(order)-1-idx
  assert np.array_equal(traces[str(idx)+'_kind'],traces[str(mirror)+'_kind'])
  assert np.array_equal(traces[str(idx)+'_ref'],traces[str(mirror)+'_ref'])
  np.testing.assert_allclose(traces[str(idx)+'_poses'],traces[str(mirror)+'_poses'],rtol=0,atol=1e-6)
 assert frozen_sha==hashlib.sha256((cfbase/'ensemble.npz').read_bytes()+(cfbase/'frozen.json').read_bytes()).hexdigest()
 summary={}
 for pol in dict.fromkeys(order):
  rr=[r for r in runs if r['policy']==pol];ds=np.concatenate([traces[str(r['rep'])+'_dt'][1:] for r in rr])
  summary[pol]=dict(fps=float(1/ds.mean()),p50_ms=float(np.median(ds)*1000),p95_ms=float(np.quantile(ds,.95)*1000),per_rep_fps=[s['fps'] for s in rr],native=rr[0]['native'],ate=rr[0]['ate_common_m'],rpe_translation_m=rr[0]['rpe_translation_m'],rpe_rotation_deg=rr[0]['rpe_rotation_deg'],depth_pct=rr[0]['depth_vs_native_pct'])

 for s in summary.values():s['ratio_vs_fixed']=s['fps']/summary['fixed']['fps']
 result_path.parent.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(result_path.with_suffix('.traces.npz'),ids=ids,**traces)
 result=dict(scene=m['scene'],dataset=m['dataset'],start=start,length=length,order=order,summary=summary,runs=runs,v1_configs=confs,v2_configs=controller.con,v2_frozen_sha256=frozen_sha,
    timing='Four policies, rotated and mirrored, with age4 added as a deterministically specified mechanism check. Synchronized GPU inputs, each frame processed causally; exclude common starting frame from timing only. Real matching/recovery/camera/dense and reference update timed. Full original commit prefix before clip. PIL decoded images common to both; RGB-to-gray resize, all 10 feature calculations and ridge predictions timed for imitation. Frozen decision parity independently validated per frame against offline predictor.')
 dump(result_path,result)
 return result


def run(model):
 out=root/'outputs/key4_effect_v2';old=root/'outputs/key4_effect_round';cfg=json.loads((old/'imitation/frozen.json').read_text());data=root/'evaluation/lingbot2_vs_abot_20261130/data'
 assert (out/'controller/frozen.json').is_file() and (out/'controller/ensemble.npz').is_file()
 for seq in ['kitti/08','7scenes/office','vbr/colosseo_train0_processed_aligned']:
  tag=seq.replace('/','-')+'_511';dest=out/'blind_timing'/(tag+'.json');file=out/'test_pairs'/(tag+'.npz')
  if dest.exists():continue
  assert file.is_file()
  run_clip(model,data/seq/'manifest.json',511,96,file,dest,cfg)
 from blind_report import render
 render()
 print('BLIND_TIMINGS_DONE',flush=True)
