"""Real full-head body-frame paired probe; every emitted frame is strictly causal."""
from pathlib import Path
import sys, json, time,gc
from functools import partial
import numpy as np, torch
ROOT=Path(__file__).resolve().parents[2]
for folder in ('baseline/lingbot-map-v2','acc-research/experiments/lingbot2_history','evaluation/lingbot2_fast','experiments/lingbot_motion_pilot'):
 sys.path.insert(0,str(ROOT/folder))
from lingbot_map2 import load_model
from cache import FastCache
from stream import Stream
from data_geometry import open_sequence
from run_real import clip_pose_metrics
from scipy.spatial.transform import Rotation
OUT=ROOT/'outputs/lingbot_history_effect/online'
def save(f,v):
 p=OUT/f;tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=2,allow_nan=False));tmp.replace(p)
def sync():torch.cuda.synchronize()
W=96;N=96
def key(i):return i<8 or (i-8)%(2 if i<W else 4)==0
def cpu(x):return x.detach().float().cpu().numpy().copy()
def measure(model,seq,name,frames,mode,rep):
 gc.collect();sync();st=Stream(model,output_device='cuda');model._stream=st;reads=0;phase=0
 zrows=[];prows=[];ks=[];times=[];probes=[];bias=None;beg=time.monotonic()
 for i,x in enumerate(frames):
  if i==W:torch.cuda.reset_peak_memory_stats();assert st._count>=50;sync()
  sync();t=time.perf_counter()
  write=key(i);sparse=mode!='full' and not write and st.ready and st._count>=24
  if st.ready:st._paged.sampled_read=sparse
  d=st.online(x,persistent=write)
  hp=False
  if sparse:
   if mode=='probe8' and reads%8==phase:
    cheap=d['poses_c2w'][-1].clone();st._paged.sampled_read=False
    full=st.online(x,persistent=False);P=full['poses_c2w'][-1]
    d=full;Rc=cheap[:3,:3];bias=(Rc.T@(P[:3,3]-cheap[:3,3]),Rc.T@P[:3,:3]);hp=True
   elif mode=='probe8' and bias is not None:
    pose=d['poses_c2w'][-1];R=pose[:3,:3];C=pose[:3,3];P=pose.clone();P[:3,3]=C+R@bias[0];P[:3,:3]=R@bias[1];d['poses_c2w']=P[None]
   reads+=1
  sync();sec=time.perf_counter()-t
  if i>=W:
   times.append(sec);probes.append(hp)
   # Stash selected outputs outside timing; both depth head and confidence truly computed inside timing.
   prows.append(cpu(d['poses_c2w'][-1]));zrows.append(cpu(d['depth'][-1]).reshape(288,512)[4::8,4::8].copy());ks.append(cpu(d['intrinsics'][-1]))
 peak=torch.cuda.max_memory_allocated()/2**30;st.close();del st
 poses=np.stack(prows);dep=np.stack(zrows);keys=np.array([key(i) for i in range(W,W+N)]);start=START[name]
 gt=seq.poses[start+W:start+W+N];metrics=clip_pose_metrics(poses,gt)
 T=np.asarray(times)
 result=dict(seq=name,mode=mode,rep=rep,frames=N,commits=int(keys.sum()),probes=int(sum(probes)),fps=N/T.sum(),median_ms=float(np.median(T)*1000),p95_ms=float(np.quantile(T,.95)*1000),peak_GiB=peak,**metrics)
 fname=f"{name.split('/')[-1]}_{mode}_{rep}"
 np.savez_compressed(OUT/(fname+'.npz'),pose=poses,depth=dep,K=ks,ids=np.arange(start+W,start+W+N),times_s=T,key=keys,probe=probes)
 save(fname+'.json',result);print(result,flush=True)
 return result
START={'kitti/07':270,'7scenes/fire_seq-03':56}
def depth_metric(seq,ids,z,p,gt):
 a=p[:,:3,3]-p[:,:3,3].mean(0);b=gt[:,:3,3]-gt[:,:3,3].mean(0);u,d,v=np.linalg.svd(b.T@a);s=(d@np.array([1,1,np.sign(np.linalg.det(u@v))]))/(a*a).sum()
 truth=np.stack([seq.frame(int(i)).depth[4::8,4::8] for i in ids]);ok=(truth>0)&np.isfinite(truth)&(z>0)&np.isfinite(z)
 return 100*float(np.mean(np.abs(s*z[ok]-truth[ok])/truth[ok])),s
def main():
 ts=time.time();torch.set_num_threads(3);torch.manual_seed(42)
 weights=ROOT/'weight/lingbot-map-v2-base-streaming';model=load_model(weights/'model_weights.pt',config=weights/'config.json',compile=True,depth=True)
 model.local_layers=[];model.cache_factory=partial(FastCache,recent=16,tile=(2,2),reorder=False)
 runs=[]
 for n,start in START.items():
  seq=open_sequence(n);print('preload',n,flush=True)
  frames=[model.prepare(str(p)).to(model.device) for p in seq.images[start:start+W+N]]
  assert len(frames)==W+N
  dirs=(('full','cheap','probe8'),('probe8','cheap','full')) if n.startswith('kitti') else (('probe8','cheap','full'),('full','cheap','probe8'))
  for rep,order in enumerate(dirs):
   for mode in order:
    fname=f"{n.split('/')[-1]}_{mode}_{rep}"
    if (OUT/(fname+'.json')).exists():
     v=json.loads((OUT/(fname+'.json')).read_text())
    else:v=measure(model,seq,n,frames,mode,rep)
    if n.startswith('7scenes') and 'depth_absrel_pct' not in v:
     z=np.load(OUT/(fname+'.npz'))
     v['depth_absrel_pct'],v['alignment_scale']=depth_metric(seq,z['ids'],z['depth'],z['pose'],seq.poses[z['ids']]);save(fname+'.json',v)
    runs.append(v);save('runs.json',runs)
  del frames
 summary={}
 for s in START:
  table={}
  for mode in ['full','cheap','probe8']:
   rr=[r for r in runs if r['seq']==s and r['mode']==mode]
   table[mode]={k:float(np.mean([r[k] for r in rr])) for k in rr[0] if k in ['fps','rpe_rotation_deg','ate_m','depth_absrel_pct','p95_ms','peak_GiB']}
   table[mode]['fps_by_rep']=[r['fps'] for r in rr]
  summary[s]=table
 save('summary.json',summary);print('finished',time.time()-ts)
if __name__=='__main__':main()
