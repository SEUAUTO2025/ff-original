"""Score archived RGB-D reconstruction under matched sampling, without reevaluating any policy."""
from pathlib import Path
import json, sys, csv
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; EVAL=ROOT/'evaluation/lingbot2_vs_abot_20261130'
sys.path.insert(0,str(EVAL))
from score import registered_depth,voxel,cloud_metrics,icp,sim3,transform
DEST=ROOT/'outputs/write_value_round1/motion'
def score_scene(folder):
    ref_path=folder/'age4.json'
    if not ref_path.exists():return
    b=json.loads(ref_path.read_text());seq=b['seq'];m=json.loads((EVAL/'data'/seq/'manifest.json').read_text())
    if m['dataset']!='7scenes':return
    gt=np.load(m['gt']);u,v=np.meshgrid(np.arange(4,512,8),np.arange(4,288,8))
    # 640x480 to 512x384, center-crop vertically to 288.
    x=np.rint((u+.5)/.8-.5).astype(int);y=np.rint((v+48+.5)/.8-.5).astype(int)
    frames=list(range(0,b['frames'],5));cam_gt=[];valid=[];depths=[]
    for i in frames:
        path=Path(m['images'][i]);d=registered_depth(path.with_name(path.name.replace('.color.png','.depth.png')))[y,x]
        ok=d>0;z=d[ok];valid.append(ok);depths.append(z)
        q=np.stack([(x[ok]-320)*z/525,(y[ok]-240)*z/525,z],1)
        cam_gt.append(q@gt[i,:3,:3].T+gt[i,:3,3])
    target=np.concatenate(cam_gt);colors=np.zeros_like(target);gv,_=voxel(target,colors)
    results={}
    for path in sorted(folder.glob('*.npz')):
        rowfile=path.with_suffix('.json')
        if not rowfile.exists():continue
        with np.load(path) as z:P,D,K=z['poses'],z['depth'],z['K']
        pred=[];absrel=[]
        for j,i in enumerate(frames):
            ok=valid[j];d=D[i][ok].astype(float);intr=K[i]
            pt=np.stack([(u[ok]-intr[0,2])*d/intr[0,0],(v[ok]-intr[1,2])*d/intr[1,1],d],1)
            pred.append(pt@P[i,:3,:3].T+P[i,:3,3])
            absrel.append(np.mean(np.abs(b['native_scale']*d-depths[j])/depths[j]))
        pred=np.concatenate(pred);pv,_=voxel(transform(pred,*sim3(pred,target)),colors)
        aligned,_,_=icp(pv,gv);results[path.stem]=dict(depth_absrel_gt_pct=100*np.mean(absrel),**cloud_metrics(aligned,gv))
    (folder/'cloud.json').write_text(json.dumps(dict(sampled_frames=len(frames),points=len(target),geometry='common pixels every 5th frame, stride 8 pixels, independently Sim3+ICP',scores=results),indent=2))
def tables():
    rows=[]
    for path in sorted(DEST.glob('*/*/*.json')):
        if path.stem=='cloud':continue
        d=json.loads(path.read_text())
        if 'fps' not in d:continue
        ref=json.loads(path.with_name('age4.json').read_text());cloud=path.with_name('cloud.json')
        dense=json.loads(cloud.read_text())['scores'].get(path.stem,{}) if cloud.exists() else {}
        rows.append(dict(split=path.parent.parent.name,seq=d['seq'],policy=d['policy'],frames=d['frames'],fps=d['fps'],
                         speedup=d['fps']/ref['fps'],ate_m=d['ate_local_sim3_m'],ate_common_m=d['ate_common_m'],rpe_deg=d['rpe_rotation_deg'],
                         rpe_m=d['rpe_translation_m'],depth_teacher_pct=d['depth_delta_pct'],f1_5cm=dense.get('f1_05_percent'),
                         depth_gt_pct=dense.get('depth_absrel_gt_pct'),cheap=d['counts'].get('cheap',0),failed=d['counts'].get('failed_cheap_native',0)))
    if rows:
        with (DEST/'metrics.csv').open('w') as f:
            w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    for folder in sorted(DEST.glob('*/7scenes-*')):score_scene(folder)
    tables()
