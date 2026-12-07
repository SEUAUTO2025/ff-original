"""Online LingBot timings, same real immutable commit stream for all decision policies."""
import json, math, os, sys, time
from pathlib import Path
import numpy as np, torch, cv2
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'experiments/surface_budget'))
sys.path.insert(0,str(root/'experiments/key4_refresh_value'))
from time_policy import gpu_processes
from metrics import teacher_scale, summarize_pose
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
 import route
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
 order=['fixed','clock','adaptive','adaptive','clock','fixed']
 if config_blob['params']==config_blob['clock_params']:order=['fixed','adaptive','adaptive','fixed']
 confs={'fixed':{},'clock':config_blob['clock_params'],'adaptive':config_blob['params']}
 runs=[];traces={}
 def one(pol,rep,N,record):
  nonlocal coverage
  if record:check_gpu()
  cv2.setRNGSeed(42);torch.manual_seed(42)
  s=Regional(model,'matching');model._stream=s
  dts=[];poses=[];actions=[];refs=[];covers=[]
  try:
   for i in sorted(x for x in com if x<start):Stream.online(s,frames[i],persistent=True)
   prev_cov=1.;prev_age=0
   for j,idx in enumerate(ids[:N]):
    i=int(idx);f=frames[i];commit=i in com;s.rid=i
    torch.cuda.synchronize();t=time.perf_counter()
    a=int(s.anchor_id);age=i-a;reg=i<8 or (i-7)%4==0
    if j==0:full,prom=True,True
    elif pol=='fixed':full,prom=commit or reg,reg
    else:full,prom=route.decide(confs[pol],i,commit,a,prev_cov,prev_age,stride)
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
    torch.cuda.synchronize();dts.append(time.perf_counter()-t)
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
  row=summarize_pose(P,gt,teacher_scale(pairs['native_pose'],gt),native_poses=pairs['native_pose'])
  row.update(policy=pol,rep=rep,fps=float(1/dt[1:].mean()),p95_ms=float(np.quantile(dt[1:],.95)*1000),
        native=int((~tracked).sum()),native_timed=int((~tracked[1:]).sum()),paid=int(np.isin(actions[1:],['scheduled','fallback']).sum()),
        failed=int(fail.sum()),routed_matches=int(tracked.sum()),depth_vs_native_pct=float(depths.mean()*100),
        pairs_pose_max_abs=err,pairs_agree=True,gpu_processes=procs)
  runs.append(row);traces[str(rep)+'_dt']=dt;traces[str(rep)+'_poses']=P;traces[str(rep)+'_kind']=actions;traces[str(rep)+'_ref']=refs;traces[str(rep)+'_last_coverage']=covers
  print(m['scene'],start,rep,pol,'fps',round(row['fps'],2),'paid',row['paid'],'ATE',round(row['ate_common_m'],4),flush=True)
 try:
  for pol in dict.fromkeys(order):one(pol,-1,min(16,length),False)
  for rep,pol in enumerate(order):one(pol,rep,length,True)
 finally:tracking.splat=splat
 summary={}
 for pol in dict.fromkeys(order):
  rr=[r for r in runs if r['policy']==pol];ds=np.concatenate([traces[str(r['rep'])+'_dt'][1:] for r in rr])
  summary[pol]=dict(fps=float(1/ds.mean()),p95_ms=float(np.quantile(ds,.95)*1000),native=rr[0]['native'],ate=rr[0]['ate_common_m'],rpe_translation_m=rr[0]['rpe_translation_m'],rpe_rotation_deg=rr[0]['rpe_rotation_deg'],depth_pct=rr[0]['depth_vs_native_pct'])
 if 'clock' not in summary:summary['clock']={**summary['adaptive'],'identical_to':'adaptive'}
 for s in summary.values():s['ratio_vs_fixed']=s['fps']/summary['fixed']['fps']
 result_path.parent.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(result_path.with_suffix('.traces.npz'),ids=ids,**traces)
 result=dict(scene=m['scene'],dataset=m['dataset'],start=start,length=length,order=order,summary=summary,runs=runs,configs=confs,
    timing='Mirrored order; synchronized GPU inputs, each frame processed causally; exclude common starting frame from timing only. Real matching/recovery/camera/dense and reference update timed. Full original commit prefix before clip.')
 dump(result_path,result)
 return result

def run(model):
 out=root/'outputs/key4_effect_round';sel=out/'route_selected.json'
 while not sel.exists():time.sleep(2)
 cfg=json.loads(sel.read_text())
 for seq in ['kitti/07','7scenes/fire','vbr/spagna_train0_processed_aligned']:
  stem=seq.replace('/','-')+'_319';dest=out/'live'/(stem+'.json')
  if not dest.exists():run_clip(model,root/'evaluation/lingbot2_vs_abot_20261130/data'/seq/'manifest.json',319,80,root/'outputs/key4_refresh_value/pairs'/(stem+'.npz'),dest,cfg)
 print('Original heldout timings done.',flush=True)
 for _ in range(450):
  if (out/'confirm_ready').exists():break
  time.sleep(2)
 else:raise TimeoutError('No confirm_ready; closing GPU session.')
 import confirm
 confirm.run(model)
