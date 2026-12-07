"""GT evaluation only. Corrections themselves use paired past predictions, never GT."""
from collections import defaultdict
from pathlib import Path
import numpy as np,json
from scipy.spatial.transform import Rotation as R
from pilot import SPLIT,REF,TEST,OUT,open_sequence
rows=[]
for s,starts in SPLIT.items():
 seq=open_sequence(s)
 for st in starts:
  f=lambda k:OUT/'outputs'/f"{s.replace('/','_')}_{st}_{k}.npz"
  if not f('recent').exists():continue
  with np.load(f('spread')) as p:PA,ZA=p['P'],p['Z']
  with np.load(f('recent')) as p:PB,ZB=p['P'],p['Z']
  cut=len(REF); ids=[*REF,*TEST]
  pgt=R.from_matrix(seq.poses[[st+i for i in TEST],:3,:3]);steps=lambda r:r[:-1].inv()*r[1:]
  rs=[R.from_matrix(a[cut:,:3,:3]) for a in [PA,PB]]
  rot=[float(np.mean(np.rad2deg((steps(pgt).inv()*steps(r)).magnitude())**2)**.5) for r in rs]
  v=dict(scene=s,start=st,rot_spread=rot[0],rot_recent=rot[1])
  if s.startswith('7scenes'):
   Z=np.array([seq.frame(st+i).depth[2::4,2::4] for i in ids]);mask=Z[:cut]>0
   gauge=np.median(Z[:cut][mask]/ZA[:cut][mask]);g=Z[cut:];m=g>0
   ref=np.log(ZA[:cut]/ZB[:cut]);scale=np.exp(ref.mean());field=np.exp(ref.mean(0))
   for name,z in [('spread',ZA[cut:]),('recent',ZB[cut:]),('recent_scale',scale*ZB[cut:]),('recent_field',field*ZB[cut:])]:
    v['depth_'+name]=float(100*np.mean(np.abs(z[m]*gauge-g[m])/g[m]))
  rows.append(v)
out=OUT/'gt.json';out.write_text(json.dumps(rows,indent=2))
for suite in ['7scenes','kitti']:
 vals=[r for r in rows if r['scene'].startswith(suite)]
 if vals:print(suite,{k:round(float(np.mean([v[k] for v in vals])),4) for k in vals[0] if k not in ('scene','start')})
