"""Independent clip-level true 7Scenes depth and cloud scoring, shared RGB/depth grid."""
from pathlib import Path
import numpy as np,json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'evaluation/lingbot2_vs_abot_20261130'))
from score import registered_depth,voxel,cloud_metrics,icp,sim3,transform
base=ROOT/'outputs/key4_effect_round/imitation';seq='7scenes/pumpkin'
d=np.load(base/'timing/7scenes-pumpkin_159.traces.npz')
m=json.loads((ROOT/'evaluation/lingbot2_vs_abot_20261130/data'/seq/'manifest.json').read_text())
S=json.loads((ROOT/'evaluation/lingbot2_vs_abot_20261130/results'/seq/'lingbot2/pose_alignment.json').read_text())['scale']
x,y=np.meshgrid(d['depth_uv_model_x'],d['depth_uv_model_y']);ix=np.rint((x+.5)/.8-.5).astype(int);iy=np.rint((y+48+.5)/.8-.5).astype(int)
P=np.load(m['gt']);truth=[];xyzs=[[],[]];absrel=[[],[]];depcount=0;nframes=0
for j,i in enumerate(d['ids']):
 if i%5:continue
 nframes+=1
 p=Path(m['images'][i]);gt=registered_depth(p.with_name(p.name.replace('.color.png','.depth.png')))[iy,ix];good=gt>0
 depcount+=int(good.sum());z=gt[good]
 g=np.stack([(ix[good]-320)*z/525,(iy[good]-240)*z/525,z],axis=-1);truth.append(g@P[i,:3,:3].T+P[i,:3,3])
 for a in range(2):
  K=d[f'{a}_intrinsics'][j];T=d[f'{a}_poses'][j];zz=d[f'{a}_depth'][j][good].astype(float);assert (zz>0).all()
  v=np.stack([(x[good]-K[0,2])*zz/K[0,0],(y[good]-K[1,2])*zz/K[1,1],zz],axis=-1)
  xyzs[a].append(v@T[:3,:3].T+T[:3,3]);absrel[a].append(float((abs(zz*S-z)/z).mean()))
truth=np.concatenate(truth);zeros=np.zeros_like(truth);gv,_=voxel(truth,zeros)
res=dict(scene=seq,frame_ids=[int(i) for i in d['ids'] if i%5==0],valid_rgbd_pixels=depcount,shared_depth_scale=S,notes='Same model-input 8px grid over center crop, every fifth raw frame; both use the same original/native whole-sequence trajectory scale for GT depth. For cloud scoring both geometry Sim3 + ICP vs same registered ground truth, using archived benchmark scorer. These are clip-specific sparse-grid diagnostics, not the full published 7Scenes score.')
for j,name in enumerate(('fixed','imitation')):
 raw=np.concatenate(xyzs[j]);aligned=transform(raw,*sim3(raw,truth));vv,_=voxel(aligned,zeros);aligned,_,_=icp(vv,gv)
 res[name]=dict(depth_gt_absrel_pct=100*np.mean(absrel[j]),**cloud_metrics(aligned,gv))
(base/'pumpkin_gt.json').write_text(json.dumps(res,indent=2));print(json.dumps(res))
