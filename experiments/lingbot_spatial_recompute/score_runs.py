"""Score paired native-resolution LingBot runs; refresh portable CSV and Markdown."""
import csv
import fcntl
from functools import lru_cache
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
LEGACY=ROOT/'evaluation/lingbot2_target_speed'
BASE=ROOT/'evaluation/lingbot2_vs_abot_20261130'
sys.path[:0]=[str(LEGACY),str(BASE)]
from score import pose_score, sim3, transform, cloud_metrics
from score_clip import backproject, centroids, registered_samples_for_image, sampled_pixels

OUT=ROOT/'outputs/lingbot_spatial_recompute'
OFFICIAL=ROOT/'outputs/lingbot2_internal_compute/inputs'
def read(p): return json.loads(p.read_text())
def atom(p,data):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(data);t.replace(p)

@lru_cache(maxsize=16)
def targets(scene,ids):
    root=OFFICIAL if '_seq-' in scene else BASE
    m=read(root/'data'/scene/'manifest.json')
    return np.load(m['gt'])[list(ids)],m['images']

@lru_cache(maxsize=12)
def truth_cloud(scene,raw_ids,sample_ids):
    gt,images=targets(scene,raw_ids)
    x,y,u,v=sampled_pixels()
    K=np.array([[525.,0,320],[0,525.,240],[0,0,1.]])
    dep=np.stack([registered_samples_for_image(images[i],u,v) for i in sample_ids])
    valid=dep>0
    cloud=[backproject(u[mask],v[mask],d[mask],K,gt[i-raw_ids[0]]) for i,d,mask in zip(sample_ids,dep,valid)]
    return dep,centroids(cloud)

def score(path):
    m=read(path/'meta.json')
    ids=tuple(m['raw_ids']);n=len(ids);scene=m['sequence']
    poses=np.load(path/'poses.npy');gt,_=targets(scene,ids)
    assert n==m['frames'] and np.array_equal(np.diff(ids),np.ones(n-1))
    quality,_,_,_,rt,rr=pose_score(poses,gt)
    keys=np.isin(ids,m['commit_ids'])
    rates=np.load(path/'timing.npz')
    out=dict(group=path.relative_to(OUT/'runs').parts[0],policy=m['policy'],scene=scene,start=ids[0],frames=n,
             commit_frames=int(keys.sum()),fps=m['fps'],io_fps=m['with_io_fps'],p95_ms=m['p95_ms'],peak_gib=m['peak_gib'],**quality)
    for role,mask in [('ordinary_pair',~keys[1:]&~keys[:-1]),('key_boundary',keys[1:]^keys[:-1])]:
        if mask.any():
            out[role+'_rpe_deg']=float(np.sqrt(np.mean(rr[mask]**2)))
            out[role+'_rpe_m']=float(np.sqrt(np.mean(rt[mask]**2)))
    for name,mask in [('ordinary',~keys),('key',keys)]:
        if mask.any():out[name+'_ms']=float(1000*rates['seconds'][mask].mean())
    dense=path/'depth_samples.npz'
    if dense.is_file():
        with np.load(dense) as sample:
            sj=tuple(int(i) for i in sample['ids']);z=sample['depth'].astype('float64');ki=sample['intrinsics']
        dep,cloud=truth_cloud(scene,ids,sj)
        ix=np.asarray(sj)-ids[0]; x,y,_,_=sampled_pixels()
        scale,rot,trans=sim3(poses[keys,:3,3],gt[keys,:3,3])
        aligned=poses.copy();aligned[:,:3,3]=transform(poses[:,:3,3],scale,rot,trans)
        aligned[:,:3,:3]=rot@Rotation.from_matrix(poses[:,:3,:3]).as_matrix()
        z=z*scale;mask=dep>0
        assert np.isfinite(z[mask]).all() and (z[mask]>0).all()
        points=[backproject(x[v],y[v],d[v],k,aligned[i]) for v,d,k,i in zip(mask,z,ki,ix)]
        cm=cloud_metrics(centroids(points),cloud)
        out['f1_5cm_pct']=cm['f1_05_percent']
        out['cd_m']=cm['cd_m']
        ordinary=mask & ~keys[ix,None,None]
        if ordinary.any():out['ordinary_absrel_pct']=float(100*np.mean(np.abs(z[ordinary]-dep[ordinary])/dep[ordinary]))
    atom(path/'spatial_quality.json',json.dumps(out,indent=2,allow_nan=False)+'\n')
    return out

def main():
    rows=[]
    for m in sorted((OUT/'runs').glob('*/*/*/*/meta.json')):
        cache=m.with_name('spatial_quality.json')
        rows.append(read(cache) if cache.is_file() else score(m.parent))
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row));tmp=OUT/'metrics.csv.tmp'
    with tmp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    tmp.replace(OUT/'metrics.csv')
    groups={}
    for v in rows:groups.setdefault((v['group'],v['policy']),[]).append(v)
    lines=['# LingBot 原生 512×288 空间重算实验','',
        '全部方法逐帧运行原位姿头和深度头。单卡串行计时，保留完整关键帧。开发、跨场景验证、独立确认分别列出。FPS 含选区、关键帧缓存和普通帧推理，读图速度单列。跨不同片段组合的行不能直接比较。室内 F1 沿用本轮短段基线的关键帧中心对齐，范围与整序列几何 Sim(3)+ICP 不同。','',
        '| 组别 | 方法 | 已评分片段 | 推理 FPS | 含读图 FPS |','|---|---|---:|---:|---:|']
    for (group,pol),g in groups.items():
        n=sum(x['frames'] for x in g)
        fps=n/sum(x['frames']/x['fps'] for x in g);io=n/sum(x['frames']/x['io_fps'] for x in g)
        lines.append(f'| {group} | {pol} | {len(g)} | {fps:.2f} | {io:.2f} |')
    lines+=['','| 组别 | 方法 | 片段 | ATE m ↓ | 平移 RPE m ↓ | 旋转 RPE ° ↓ | 室内 F1@5cm % ↑ |','|---|---|---|---:|---:|---:|---:|']
    for v in rows:
        f1=f"{v['f1_5cm_pct']:.2f}" if 'f1_5cm_pct' in v else '—'
        lines.append(f"| {v['group']} | {v['policy']} | {v['scene']} | {v['ate_m']:.4f} | {v['rpe_translation_m']:.4f} | {v['rpe_rotation_deg']:.4f} | {f1} |")
    atom(OUT/'results.md','\n'.join(lines)+'\n')
    if any(r['policy'].startswith('lightweight_patch.') for r in rows):
        from analysis_lightweight import main as compare_lightweight
        compare_lightweight()
    print(len(rows),'scored',flush=True)

if __name__=='__main__':
    # Multiple GPU dispatchers and manual scorers share per-run JSON and summary output.
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.scoring.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()
