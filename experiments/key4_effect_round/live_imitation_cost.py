"""CPU-only microdiagnostic after live evaluation; actual selected counts/states on frozen clips."""
from pathlib import Path
import json,time,sys
import numpy as np
from PIL import Image
from imitate import basis
root=Path(__file__).resolve().parents[2];out=root/'outputs/key4_effect_round/imitation'
with np.load(out/'frozen_fit.npz') as z:mu,sd,qt,w=(z[k] for k in ('mu','sd','qt','w'))
rows=[]
for seq in ['kitti/10','7scenes/pumpkin','vbr/campus_train1_processed_aligned']:
 tag=seq.replace('/','-')+'_159';d=json.loads((root/'evaluation/lingbot2_vs_abot_20261130/data'/seq/'manifest.json').read_text());raw={}
 f=out/'timing'/(tag+'.traces.npz')
 with np.load(f) as z: ids=z['ids'];refs=z['1_ref'];cov=z['1_last_coverage'];kinds=z['1_kind']
 for i in ids:
  with Image.open(d['images'][i]) as im:raw[i]=im.copy()
 stride=int(np.ceil(d['frames']/320));measure=[]
 for rep in range(8):
  gs={};q=feat=0
  for j,i in enumerate(ids):
   t=time.perf_counter_ns();u=np.array(raw[i].convert('L').resize((32,18),Image.Resampling.BILINEAR),float)/255.;gs[i]=u;t1=time.perf_counter_ns();q+=t1-t
   if j==0 or kinds[j].startswith('commit') or i-refs[j]>=9:continue
   a=refs[j];age=i-a;v=gs[a];last=gs[i-1]-v;diff=u-v
   contrast=(2*np.mean((u-u.mean())*(v-v.mean()))+.0009)/(u.var()+v.var()+.0009)
   vec=np.array([age/4,min((8-i)%stride,12)/6,float((i-7)%4==0),1-cov[j-1] if age>1 else 0.,abs(diff).mean(),abs(diff-diff.mean()).mean(),1-contrast,np.quantile(abs(diff),.85),abs(last).mean(),abs(u-gs[i-1]).mean()])
   pred=basis(vec,mu,sd,qt)@w;feat+=time.perf_counter_ns()-t1
  if rep>0:measure.append((np.array([q,feat])/len(ids)/1e6).tolist())
 row=dict(seq=seq,input_size=raw[ids[0]].size,gray_resize_ms=float(np.median([x[0] for x in measure])),stats_predict_ms=float(np.median([x[1] for x in measure])))
 print(row);rows.append(row)
(out/'feature_cost_micro.json').write_text(json.dumps(rows,indent=2))
