"""Predeclared continuous held-out sequences; same decode/cover-resize for both. Frozen v1 imitation weights."""
import sys,json,math,time,os,subprocess
from pathlib import Path
import numpy as np,torch,cv2
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];S=ROOT/'experiments'
for folder in [S/'surface_budget',S/'key4_refresh_value',S/'key4_effect_round',S/'key4_effect_v2']:sys.path.insert(0,str(folder))
from ling_exp import Regional
import tracking
from lingbot_map2.aggregator.stream import Stream
from lingbot_map2.utils.load_fn import cover_resize,uniform_keyframe_ids
from imitate import basis
from time_policy import gpu_processes
from fastthumb import thumbnail
import importlib.util
lib=importlib.util.spec_from_file_location('key4_exact_export',ROOT/'evaluation/key4_full_20261204/ling.py');mod=importlib.util.module_from_spec(lib);lib.loader.exec_module(mod)
out=ROOT/'outputs/key4_effect_v2/long'; out.mkdir(parents=True,exist_ok=True)
DATA=ROOT/'evaluation/lingbot2_vs_abot_20261130/data'
DB=ROOT/'outputs/lingbot_key4_uniform320/results'
TRAIN=ROOT/'outputs/key4_effect_round/imitation'
def dump(f,x):
 t=f.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False));t.replace(f)
def gpu_ok():
 rows=gpu_processes()
 return rows is not None and all(int(q.split(',')[0])==os.getpid() for q in rows)
def feat(u,v,p,h,i,stride,cov):
 diff=u-v
 score=(2*np.mean((u-u.mean())*(v-v.mean()))+.0009)/(u.var()+v.var()+.0009)
 return np.array([h/4,min((8-i)%stride,12)/6,float((i-7)%4==0),1-cov if h>1 else 0.,abs(diff).mean(),abs(diff-diff.mean()).mean(),1-score,np.quantile(abs(diff),.85),abs(p-v).mean(),abs(u-p).mean()])
@torch.inference_mode()
def infer(model,seq,limit,label):
 manifest=DATA/seq/'manifest.json';m=json.loads(manifest.read_text());paths=m['images'][:limit or None]
 dest=out/seq/label;dest.mkdir(parents=True,exist_ok=True)
 if (dest/'done.json').exists():return
 native_depth=seq.startswith('7scenes') and label!='fixed'
 if native_depth:(dest/'dense').mkdir(exist_ok=True)
 with np.load(TRAIN/'frozen_fit.npz') as z:ws=tuple(z[k] for k in ('mu','sd','qt','w'))
 cut=json.loads((TRAIN/'frozen.json').read_text())['threshold']
 if label=='v2':
  from train_controller import Controller
  controller=Controller.load()
 n=len(paths);com=set(uniform_keyframe_ids(m['frames'],prefix=8));stride=math.ceil(m['frames']/320)
 cv2.setRNGSeed(42);torch.manual_seed(42);ss=Regional(model,'matching');model._stream=ss
 base_splat=tracking.splat;current_cov=None;prev_cov=1.;ref_thumb=prev_thumb=None
 def cap(*args,**kw):
  nonlocal current_cov
  v=base_splat(*args,**kw);current_cov=v[2];return v
 tracking.splat=cap
 sec=[];e2e=[];poses=[];actions=[];shared=True
 try:
  for i,fname in enumerate(paths):
   if i%128==0:
    shared=shared and gpu_ok()
    dump(out/'progress.json',dict(sequence=seq,method=label,frame=i,total=n))
   ext0=time.perf_counter()
   with Image.open(fname) as im:raw=np.array(im.convert('RGB'),dtype=np.uint8)
   rgb=cover_resize(raw.astype(np.float32),(512,288))
   fr=(torch.from_numpy(rgb[None]).permute(0,3,1,2).float()/255)[None].to(model.device)
   if i==0:assert torch.equal(fr,model.prepare(fname).to(model.device))
   ss.rid=i;commit=i in com;regular=i<8 or (i-7)%4==0
   torch.cuda.synchronize();t=time.perf_counter();h=i-ss.anchor_id
   if label=='fixed':full=commit or regular;promote=regular
   elif label=='age4':full=commit or h>=4;promote=full
   elif label=='v2':
    u=thumbnail(raw)
    if commit or h>=controller.con['maxage']:full=promote=True
    else:full,promote=controller.decide(i,commit,ss.anchor_id,stride,feat(u,ref_thumb,prev_thumb,h,i,stride,prev_cov))
   elif label=='fast':
    u=thumbnail(raw)
    full=bool(commit or h>=9 or (basis(feat(u,ref_thumb,prev_thumb,h,i,stride,prev_cov),*ws[:3])@ws[3]>=cut));promote=full
   else:raise ValueError(f'Unknown route {label}')
   if full:
    p=Stream.online(ss,fr,persistent=commit);kind='native'
    if promote and p is not None:ss.anchor_update(model.prepare(fr),p);prev_cov=1.
   else:
    p=ss.online(fr,persistent=False);kind='match' if ss.tracked else 'fallback'
    prev_cov=float(current_cov) if kind=='match' else 1.
   if label in ('fast','v2'):
    if (promote or kind=='fallback') and p is not None:ref_thumb=u
    prev_thumb=u
   torch.cuda.synchronize();end=time.perf_counter();sec.append(end-t);e2e.append(end-ext0);actions.append(kind)
   if p is not None:
    a=p['poses_c2w'].reshape(-1,4,4).float().cpu().numpy()
    first=i+1-len(a);assert first==len(poses);poses.extend(a.copy())
    if native_depth:
     for j,idx in enumerate(range(first,i+1)):
      if idx%5==0:mod.export_dense(dest,idx,j,p,a[j],actions[idx]=='match')
  assert len(poses)==n and ss._count==sum(i<n for i in com)
 finally: ss.close();tracking.splat=base_splat
 shared=shared and gpu_ok();P=np.asarray(poses);np.save(dest/'poses_raw.npy',P);np.savez_compressed(dest/'timing_and_route.npz',model=sec,with_decode=e2e,actions=actions)
 parity=None
 if label=='fixed':
  reference=np.load(DB/seq/'poses_raw.npy')[:n];parity=float(np.abs(P-reference).max());assert parity<=1e-4,parity
 d=dict(model=label,frames=n,source_frames=m['frames'],fps=float(1./np.mean(sec[64:])),p95_ms=float(1000*np.quantile(sec[64:],.95)),fps_with_decode_and_upload=float(1./np.mean(e2e[64:])),native=n-actions.count('match'),fallback=actions.count('fallback'),gpu_exclusive_at_sampled_boundaries=shared,fixed_archive_max_abs=parity,full_sequence=n==m['frames'])
 dump(dest/'inference.json',d);dump(dest/'done.json',d)
 print('LONG_DONE',seq,label,d,flush=True)
def run(model):
 plan=[('kitti/03',0,['fixed','fast']),('7scenes/office',0,['fast','fixed']),('vbr/colosseo_train0_processed_aligned',768,['fixed','fast'])]
 dump(out/'plan.json',dict(plan=plan,weights=str(TRAIN/'frozen_fit.npz'),quality_protocol='common Sim3 per method per official scorer; cropped VBR evaluated on same 768 frame prefix. No fits on these sequences. Fixed archive pose parity checked.'))
 from expand_pairs import run as expand
 expand(model)
 for seq,n,methods in plan:
  for lab in methods:infer(model,seq,n,lab)
  if not seq.startswith('7scenes'):
   score(seq,n,methods)
 # Dense scorer runs after GPU timings to keep CPU/export work out of measured intervals.
 score('7scenes/office',0,['fixed','fast'])
 dump(out/'progress.json',dict(phase='complete'))
def score(seq,n,methods):
 from shutil import copyfile
 # CPU scorer for dense geometry and official pose metrics; baseline cloud already scored
 m=json.loads((DATA/seq/'manifest.json').read_text());route=out/seq
 if n:
  m['images']=m['images'][:n];m['frames']=n;g=np.load(m['gt'])[:n];np.save(route/'gt_clip.npy',g);m['gt']=str(route/'gt_clip.npy')
 mf=route/'manifest.score.json';dump(mf,m)
 for lab in methods:
  dest=route/lab
  if (dest/'metrics.json').exists():continue
  if not n and lab=='fixed':copyfile(DB/seq/'metrics.json',dest/'metrics.json');continue
  with (dest/'score.log').open('w') as fd:
   subprocess.run([str(ROOT/'env/abot-recon/bin/python'),str(ROOT/'evaluation/lingbot2_vs_abot_20261130/score.py'),'--manifest',str(mf),'--output',str(dest)],stdout=fd,stderr=subprocess.STDOUT,check=True)

def run_additional(model):
 # Results from continuous sequences are never used for model fitting.
 spec=[('kitti/03',0,['v2','age4']),('7scenes/office',0,['age4','v2']),('vbr/colosseo_train0_processed_aligned',768,['v2','age4'])]
 dump(out/'alternatives_plan.json',dict(plan=spec,description='Frozen v2 committee and deterministic four-frame age since latest usable reference. Additional comparative runs, one pass per sequence.'))
 for seq,n,methods in spec:
  for lab in methods:infer(model,seq,n,lab)
  if not seq.startswith('7scenes'):score(seq,n,methods)
 score('7scenes/office',0,['age4','v2'])
 dump(out/'additional_progress.json',dict(phase='complete'))
