"""Within-frame regional 3-D NN precision/recall. GT ray coordinates and no ICP or per-frame alignment."""
from pathlib import Path
import json,argparse
import numpy as np
from scipy.spatial import cKDTree
from geometry_select import OUT,open_sequence
ROOT=OUT.parent
def put(p,s):t=p.with_suffix('.tmp');t.write_text(s);t.replace(p)
def raster(a):
 a=np.asarray(a).squeeze()
 if a.shape[-2:]==(288,512):return a[...,4::8,4::8]
 if a.shape[-2:]==(36,64):return a
 raise ValueError(f'Unsupported prediction grid {a.shape}')
def point_counts(zpred,zgt,predvalid,region,rays,thr=.05):
 # Region's GT-positive pixel set defines class on both clouds. Supported predictions only.
 select=region&(zgt>0);ok=select&predvalid
 gt=rays[select]*zgt[select,None];pr=rays[ok]*zpred[ok,None]
 if not len(gt) or not len(pr):return np.array([0,len(pr),0,len(gt)],dtype=np.int64)
 return np.array([(cKDTree(gt).query(pr)[0]<=thr).sum(),len(pr),(cKDTree(pr).query(gt)[0]<=thr).sum(),len(gt)],dtype=np.int64)
def score_model(paths,seq,gt):
 base=next((p for p in paths if p.stem in ('full','native')),None)
 if base is None:return []
 with np.load(base) as a:
  if not {'warm_id','warm_z'}<=set(a.files):return []
  wid=int(a['warm_id'].ravel()[-1]);wz=raster(a['warm_z']);wg=seq.frame(wid).depth[4::8,4::8];ok=(wg>0)&np.isfinite(wz)&(wz>0)
  scale=float(np.median(wg[ok]/wz[ok]));assert .00001<scale<10000
 uv=np.stack([gt['x'],gt['y'],np.ones_like(gt['x'])],axis=-1);regions=['seen','new','new_interior','new_outer','new_fov','new_occluded'];out=[]
 edge=(np.minimum(gt['x'],511-gt['x'])<64)|(np.minimum(gt['y'],287-gt['y'])<36)
 for path in paths:
  cache=OUT/'point_cache'/(path.parent.parent.name+'__'+path.parent.name+'__'+path.stem+'.json');cache.parent.mkdir(exist_ok=True)
  stamp=[path.stat().st_mtime_ns,base.stat().st_mtime_ns]
  if cache.exists():
   cached=json.loads(cache.read_text())
   if cached['stamp']==stamp:out.append(cached['row']);continue
  with np.load(path) as a:
   if not {'ids'}<=set(a.files) or not ('z'in a.files or 'depth'in a.files):continue
   ix=np.searchsorted(gt['ids'],a['ids']);assert np.array_equal(gt['ids'][ix],a['ids'])
   z=scale*raster(a['z'] if 'z' in a.files else a['depth'])
   valid=np.isfinite(z)&(z>0)
   for k in ('support','conf','confidence'):
    if k in a.files:
     valid &= raster(a[k])>0;break
  row=dict(path=str(path.relative_to(ROOT)),scale=scale)
  counts={}
  for n,reg in enumerate(regions,1):
   cs=np.zeros(4,dtype=int)
   for i,j in enumerate(ix):
    if gt['key'][j]:continue
    rays=uv@np.linalg.inv(gt['K'][j]).T
    m=gt['mask'][j]; c=gt['cause'][j]
    mask=(m==1) if reg=='seen' else (m==2)
    if reg=='new_interior':mask=mask&~edge
    elif reg=='new_outer':mask=mask&edge
    elif reg=='new_fov':mask=mask&(c==1)
    elif reg=='new_occluded':mask=mask&(c==2)
    cs+=point_counts(z[i],gt['depth'][j],valid[i],mask,rays)
   pc=cs[0]/max(cs[1],1);rc=cs[2]/max(cs[3],1)
   row[reg]=dict(f1_pct=100*2*pc*rc/max(pc+rc,1e-12),precision_pct=100*pc,recall_pct=100*rc,n_pred=int(cs[1]),n_gt=int(cs[3]),n_hit_pred=int(cs[0]),n_hit_gt=int(cs[2]))
  out.append(row);put(cache,json.dumps(dict(stamp=stamp,row=row)))
 return out
def main():
 ap=argparse.ArgumentParser();ap.add_argument('families',nargs='*',default=['ling','abot']);a=ap.parse_args();rows=[]
 for g in sorted(OUT.glob('*.npz')):
  gt=np.load(g);scene,start=g.stem.rsplit('_',1);seq=open_sequence('7scenes/'+scene)
  for family in a.families:
   paths=list((ROOT/family/g.stem).glob('*.npz'))
   if paths:rows.extend(score_model(paths,seq,gt))
 if not rows:return
 put(OUT/'regional_points.json',json.dumps(rows,indent=2))
 lines=['# 同帧局部点云：按表面是否新显露评分','','在各方法共享的 RGB 相机射线上，以 GT 内参分别反投影预测深度与真实深度。用同一模型的完整预热关键帧一次性定尺度；不做 ICP、位姿拟合或逐帧对齐。对每个普通帧分别在相同类别内作双向三维欧氏最近邻检索（5 cm），汇总该段点数后求 precision / recall / F1。不支持的预测不计入候选点，但对应真值点保留在召回率分母。36×64 栅格抽样及邻点可互相命中；该指标衡量当前视图的三维形状，不代表融合全局地图的 F1。','','| 序列与策略 | 新面召回 % | 新面精确率 % | 新面 F1 % | 旧面 F1 % | 真值新面点 |','|---|---:|---:|---:|---:|---:|']
 for v in rows:
  a,b=v['new'],v['seen'];lines.append(f"| {v['path']} | {a['recall_pct']:.2f} | {a['precision_pct']:.2f} | {a['f1_pct']:.2f} | {b['f1_pct']:.2f} | {a['n_gt']} |")
 put(OUT/'regional_points.md','\n'.join(lines)+'\n');print('\n'.join(lines[6:]),flush=True)
if __name__=='__main__':main()
