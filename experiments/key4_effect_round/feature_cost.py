from imitate import *
import time
with np.load(OUT/'frozen_fit.npz') as z:mu,sd,qt,w=[z[k] for k in ('mu','sd','qt','w')]
rows=[]
for seq in ('kitti/10','7scenes/pumpkin','vbr/campus_train1_processed_aligned'):
 m=json.loads((ROOT/'evaluation/lingbot2_vs_abot_20261130/data'/seq/'manifest.json').read_text())
 imgs=[]
 for p in m['images'][159:255]:
  with Image.open(p) as im:imgs.append(im.copy())
 times=[]
 for h in range(4):
  t=time.perf_counter()
  for j,im in enumerate(imgs):
   u=np.asarray(im.convert('L').resize((32,18),Image.Resampling.BILINEAR),dtype=float)/255
   if j==0:v=prev=u
   diff=u-v;con=(2*np.mean((u-u.mean())*(v-v.mean()))+.0009)/(u.var()+v.var()+.0009)
   x=np.array([.75,.5,0,.05,abs(diff).mean(),abs(diff-diff.mean()).mean(),1-con,np.quantile(abs(diff),.85),abs(prev-v).mean(),abs(u-prev).mean()])
   _=basis(x,mu,sd,qt)@w;prev=u
   if j%4==0:v=u
  times.append(1000*(time.perf_counter()-t)/len(imgs))
 rows.append(dict(seq=seq,ms=float(np.median(times[1:])),cost='separate CPU microbenchmark: raw already decoded; thumbnail and feature+ridge on every frame, median of 3, not additive timing proof'))
(OUT/'feature_cost.json').write_text(json.dumps(rows,indent=2));print(rows)
