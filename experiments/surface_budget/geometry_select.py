"""Select challenging continuous segments by ground-truth pose only; excludes all reconstruction outputs."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/lingbot_motion_pilot'))
from data_geometry import open_sequence
OUT=ROOT/'outputs/surface_budget/geometry';OUT.mkdir(exist_ok=True,parents=True)
SCENES=['chess_seq-03','fire_seq-03','redkitchen_seq-03','pumpkin_seq-07']
WARM=16;N=80;T=WARM+N
def key(j):return bool(j<8 or (j-7)%8==0)
def main():
 candidates=[]
 for s in SCENES:
  seq=open_sequence('7scenes/'+s)
  for st in range(0,len(seq.images)-T+1,16):
   vals=[]
   for j in range(WARM,T):
    if key(j):continue
    k=j-(j-7)%8;d=np.linalg.inv(seq.poses[st+j])@seq.poses[st+k]
    # angular change plus equivalent angular change due to displacement for a nominal 2m range
    angle=Rotation.from_matrix(d[:3,:3]).magnitude()
    vals.append(np.degrees(angle+np.arctan2(np.linalg.norm(d[:3,3]),2.)))
   candidates.append(dict(scene=s,start=st,mean=float(np.mean(vals)),p90=float(np.quantile(vals,.9))))
 ranks=sorted(candidates,key=lambda r:-r['mean']);chosen=[]
 for r in ranks:
  if r['scene']=='chess_seq-03' or any(d['scene']==r['scene'] for d in chosen):continue
  chosen.append(dict(kind='challenge',**r))
  if len(chosen)==2:break
 control=next(d for d in candidates if d['scene']=='chess_seq-03' and d['start']==0)
 chosen.append(dict(kind='consecutive_control',**control))
 (OUT/'selection.json').write_text(json.dumps(dict(warm=WARM,scored=N,chosen=chosen,selection='For challenges, two distinct non-control scenes, highest ordinary-frame mean angular distance to last key + atan2(camera center distance,2m) computed from GT only. Fixed control first chess traversal 0. All candidates same length, stride 16.',candidates=ranks),indent=2))
 print(chosen)
if __name__=='__main__':main()
