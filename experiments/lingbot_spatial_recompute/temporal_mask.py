"""Exact time-coupling experiment on four native-grid spatial interventions, using saved CPU pose outputs."""
import argparse
import csv
import io
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'evaluation/lingbot2_vs_abot_20261130'))
from score import sim3

OUT=ROOT/'outputs/lingbot_spatial_recompute'
FAMILIES={'quadrant':'q','phase':'pphase'}
SCENES={'kitti/09','7scenes/office','kitti/02','7scenes/fire_seq-03','vbr/diag_train0_processed_aligned'}
REFS=('GT','native')
METRICS=('rotation_deg','translation_m')
SAME=np.eye(4)/4
SWITCH=(1-np.eye(4))/12
INDEPENDENT=np.ones((4,4))/16
for weights in (SAME,SWITCH,INDEPENDENT):
    assert np.allclose(weights.sum(0),.25) and np.allclose(weights.sum(1),.25)
READ=('sequence','raw_ids','commit_ids','warmup_start','schedule','resolution','manifest','eager')


def read(path): return json.loads(path.read_text())


def replace(path,content):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(content); tmp.replace(path)


def rotations(p):
    flat=p[...,:3,:3].reshape(-1,3,3)
    return Rotation.from_matrix(flat).as_matrix().reshape(p.shape[:-2]+(3,3))


def body_steps(poses, scale):
    r=rotations(poses)
    dt=np.diff(poses[:,:3,3],axis=0)*scale
    return r[:-1].transpose(0,2,1)@r[1:],np.einsum('nji,nj->ni',r[:-1],dt)


def exact_steps(pred,targets,scale):
    r=rotations(pred)
    t=pred[...,:3,3]*scale
    curr=r[:,None,:-1].swapaxes(-2,-1)
    steps=curr@r[None,:,1:]
    delta=np.einsum('abnij,abnj->abni',curr,t[None,:,1:]-t[:,None,:-1])
    # Arrays have [step,previous_mask,next_mask] order on disk.
    errors={}
    for name,(rot,trans) in targets.items():
        mismatch=rot.swapaxes(-2,-1)@steps
        deg=np.rad2deg(Rotation.from_matrix(mismatch.reshape(-1,3,3)).magnitude())
        errors[name,'rotation_deg']=np.square(deg.reshape(steps.shape[:3]))
        errors[name,'translation_m']=np.square(delta-trans).sum(axis=-1)
    return {k:v.transpose(2,0,1) for k,v in errors.items()}


def expected_routes(family):
    yy,xx=np.indices((18,32))
    if family=='quadrant':
        label=2*(yy>=9)+(xx>=16)
    else:
        label=2*(yy%2)+(xx%2)
    return [np.flatnonzero(label.ravel()==i) for i in range(4)]


def arms(case,family,prefix):
    paths=[case/f'{prefix}{i}@.25' for i in range(4)]
    if family=='phase' and not (paths[2]/'meta.json').exists():
        paths[2]=case/'pgrid@.25'
    return paths


def load_group(case, family, prefix):
    native_meta=read(case/'native/meta.json')
    raw=np.asarray(native_meta['raw_ids'])
    persisted=np.isin(raw,native_meta['commit_ids'])
    if not np.all(np.diff(raw)==1): raise ValueError(f'Noncontiguous clip at {case}')
    native=np.load(case/'native/poses.npy').astype('float64')
    gt=np.asarray(np.load(read(Path(native_meta['manifest']))['gt'])[raw],dtype='float64')
    same_scale=sim3(native[:,:3,3],gt[:,:3,3])[0]
    poses=[]
    for arm,expected in zip(arms(case,family,prefix),expected_routes(family)):
        info=read(arm/'meta.json')
        if any(info[k]!=native_meta[k] for k in READ):
            raise ValueError(f'Mismatched protocol at {arm}')
        pose=np.load(arm/'poses.npy')
        if not np.array_equal(pose[persisted],native[persisted]):
            raise ValueError(f'Committed pose is not native at {arm}')
        with np.load(arm/'route.npz') as route:
            routes=np.sort(route['patch_ids'],axis=-1)
            if (not np.array_equal(route['raw_ids'],raw[~persisted]) or
                    routes.shape[-1]!=144 or not np.all(routes==expected)):
                raise ValueError(f'Incorrect 25% static mask or route ids at {arm}')
        poses.append(pose)
    exact=exact_steps(np.stack(poses).astype('float64'),{
        'GT':body_steps(gt,1.),'native':body_steps(native,same_scale)},same_scale)
    return native_meta,persisted,same_scale,exact


def paired_bootstrap(values, blocks, bootstrap, seed):
    # Each interval contributes all its measured transitions with their original
    # multiplicity. Couplings use the same sampled intervals in every draw.
    labels,idx=np.unique(blocks,return_inverse=True)
    nblock=len(labels)
    mse=values.mean(0); rmse=np.sqrt(mse)
    if nblock<2:
        return mse,rmse,('',''),nblock
    accum=np.zeros((nblock,3)); np.add.at(accum,idx,values)
    counts=np.bincount(idx)
    rng=np.random.default_rng(seed)
    take=rng.integers(nblock,size=(bootstrap,nblock))
    bs=np.sqrt(accum[take].sum(1)/counts[take].sum(1)[:,None])
    lo,hi=np.quantile(bs[:,1]-bs[:,0],[.025,.975])
    return mse,rmse,(float(lo),float(hi)),nblock


def summarize(meta,persisted,scale,exact,family,case,bootstrap,output):
    n=len(persisted)
    raw=meta['raw_ids']
    # Group O→O, K→O and O→K by their starting commit boundary. The first
    # or last interval can be censored at a clip endpoint.
    intervals=np.cumsum(persisted,dtype=int)[:-1]
    old,new=persisted[:-1],persisted[1:]
    groups={'ordinary_ordinary':~old&~new,'ordinary_key':~old&new,
            'key_ordinary':old&~new,'key_key':old&new}
    loc=case.relative_to(OUT/'probes')
    arrays={f'{r}_{m}_sq':v for (r,m),v in exact.items()}
    cache=output/'matrices'/loc
    cache.mkdir(parents=True,exist_ok=True)
    temp=cache/f'{family}.tmp.npz'
    np.savez_compressed(temp,raw_ids=np.asarray(raw),committed=persisted,
                        native_to_meter_scale=np.asarray(scale),intervals=intervals,**arrays)
    temp.replace(cache/f'{family}.npz')
    rows=[]
    for cls,indices in groups.items():
        if not indices.any(): continue
        seed=int.from_bytes(hashlib.blake2s(f'{loc}/{cls}'.encode(),digest_size=4).digest(),'little')
        for (ref,metric),sq in exact.items():
            v=np.stack([np.sum(sq*w,axis=(1,2)) for w in (SAME,SWITCH,INDEPENDENT)],axis=1)
            if not np.allclose(v[:,2],.25*v[:,0]+.75*v[:,1]):
                raise ValueError('Mixture must recover independent assignment')
            mse,rmse,ci,nblock=paired_bootstrap(v[indices],intervals[indices],bootstrap,seed)
            if cls!='ordinary_ordinary' and np.ptp(mse)>1e-10*(1+mse.max()):
                raise ValueError(f'Negative control failed: {loc}/{cls}')
            rows.append(dict(folder=str(loc),sequence=meta['sequence'],schedule=meta['schedule'],
                             start=raw[0],frames=n,family=family,reference=ref,metric=metric,
                             pairs=cls,n_pairs=int(indices.sum()),n_intervals=nblock,
                             same_rmse=rmse[0],switch_rmse=rmse[1],independent_rmse=rmse[2],
                             switch_minus_same_rmse=rmse[1]-rmse[0],ci_low=ci[0],ci_high=ci[1],
                             same_mse=mse[0],switch_mse=mse[1],independent_mse=mse[2],
                             native_to_meter_scale=scale))
    return rows


def collect(output,bootstrap):
    rows=[]
    completed=set()
    for native in sorted((OUT/'probes').rglob('native/meta.json')):
        case=native.parents[1]
        for family,prefix in FAMILIES.items():
            if all((p/'meta.json').exists() for p in arms(case,family,prefix)):
                meta,keys,s,errors=load_group(case,family,prefix)
                rows.extend(summarize(meta,keys,s,errors,family,case,bootstrap,output))
                if meta['schedule']=='two' and meta['sequence'] in SCENES:
                    completed.add((family,meta['sequence']))
    if not rows: return completed
    buf=io.StringIO(); w=csv.DictWriter(buf,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    replace(output/'results.csv',buf.getvalue())
    md=['# 相同逐帧质量下，选区切换对相邻位姿的影响','',
        '每帧均有四个真实保存的 25% 教师替换结果。对所有相邻帧枚举 16 种组合，把 4 个同区、12 个换区、16 个独立组合分别等权求均方根。三种组合在前后两时刻的每个选区概率均为 1/4，单帧误差分布相同。全程使用同一条原模型轨迹拟合一次公制尺度。四象限各占一个连续区域；四相位每个 2×2 小格各选一个点。','',
        '每格给出沿用→换区的普通帧相邻误差。GT 衡量真实轨迹误差，native 衡量与逐帧完整网络的差异。','',
        '|片段|分区|普通帧对 / 区间|GT 旋转 °|GT 平移 m|native 旋转 °|native 平移 m|',
        '|---|---|---:|---:|---:|---:|---:|']
    groups={}
    for r in rows:
        if r['pairs']=='ordinary_ordinary':
            groups.setdefault((r['folder'],r['family']),{})[r['reference'],r['metric']]=r
    for (_,family),group in groups.items():
        vals=[group[r,m] for r in REFS for m in METRICS]
        tag=vals[0]
        name='四象限' if family=='quadrant' else '分散四相位'
        desc=f"|{tag['sequence']} @{tag['start']} / {tag['schedule']}|{name}|{tag['n_pairs']} / {tag['n_intervals']}|"
        md.append(desc+'|'.join(f"{r['same_rmse']:.4f} → {r['switch_rmse']:.4f}" for r in vals)+'|')
    md+=['','## 独立选区对照与分段置信区间','',
        'Δ 是换区减沿用，同一片段按关键帧区间配对重采样给出 95% 区间，首尾不完整区间保留。相邻帧共享位姿，区间数较少时置信区间需谨慎解释。','',
        '|片段与起点|方案|参考|指标|帧对 / 区间|沿用|换区|独立|Δ [95% CI]|',
        '|---|---|---|---|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['pairs']!='ordinary_ordinary':continue
        ci='—' if r['ci_low']=='' else f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}]"
        mode='象限' if r['family']=='quadrant' else '分散四相位'
        metric='旋转 (°)' if r['metric']=='rotation_deg' else '平移 (m)'
        md.append(f"|{r['sequence']} @{r['start']} / {r['schedule']}|{mode}|{r['reference']}|{metric}|{r['n_pairs']} / {r['n_intervals']}|{r['same_rmse']:.4f}|{r['switch_rmse']:.4f}|{r['independent_rmse']:.4f}|{r['switch_minus_same_rmse']:.4f} {ci}|")
    control=[abs(r['switch_minus_same_rmse']) for r in rows if r['pairs']!='ordinary_ordinary']
    if control: md.extend(['',f'所有涉及关键帧的负对照中，换区与沿用的最大 RMS 差为 {max(control):.2e}（各项原单位）。'])
    md.extend(['','16 组合逐帧的平方误差保存在 matrices/，所有参考、帧对类别和均方误差均保存在 results.csv。教师开销不作为部署测速。'])
    replace(output/'results.md','\n'.join(md)+'\n')
    print(f'{len(rows)} metrics in {output}',flush=True)
    return completed


def signature():
    return {(str(p),p.stat().st_mtime_ns) for p in (OUT/'probes').rglob('meta.json')
            if p.parent.name in ('native','pgrid@.25') or p.parent.name.startswith(('q','pphase'))}


def deployment(output):
    score=OUT/'metrics.csv'
    rows=[]
    if score.exists():
        with score.open() as source:
            for v in csv.DictReader(source):
                m=re.fullmatch(r'sparse_recompute\.(cached-)?stream(fixed|fresh)(4|8)s(\d+)_(first|two)_512',v['policy'])
                if not m:continue
                cache,kind,budget,seed,schedule=m.groups()
                rows.append(dict(group=v['group'],scene=v['scene'],start=int(v['start']),frames=int(v['frames']),
                                 budget=int(budget),seed=int(seed),schedule=schedule,policy=kind,cached=bool(cache),
                                 fps=float(v['fps']),ordinary_rpe_deg=v.get('ordinary_pair_rpe_deg',''),
                                 all_rpe_deg=v['rpe_rotation_deg'],ordinary_rpe_m=v.get('ordinary_pair_rpe_m',''),
                                 all_rpe_m=v['rpe_translation_m'],ate_m=v['ate_m'],f1_pct=v.get('f1_5cm_pct','')))
    rows.sort(key=lambda v:(v['group'],v['scene'],v['start'],v['budget'],v['seed'],v['cached'],v['policy']))
    columns='group scene start frames budget seed schedule policy cached fps ordinary_rpe_deg all_rpe_deg ordinary_rpe_m all_rpe_m ate_m f1_pct'.split()
    buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=columns);w.writeheader();w.writerows(rows)
    replace(output/'deployment.csv',buf.getvalue())
    lines=['# 真实逐帧推理的选区连贯性','',
           '在同一实验组、片段和随机种子内比对。沿用和重抽每个普通帧都生成一次随机索引，一帧内的两个区段共享选区。沿用在下一次关键帧才采用新的掩码。两者都重算锚。缓存沿用使用相同选区，将锚的稀疏输出缓存到下一次提交。','',
           '|组别 / 片段|种子|设置|推理 FPS ↑|普通 / 全部旋转 RPE ° ↓|普通 / 全部平移 RPE m ↓|ATE m ↓|室内 F1@5cm % ↑|',
           '|---|---:|---|---:|---:|---:|---:|---:|']
    fmt=lambda x,d: f'{float(x):.{d}f}' if x!='' else '—'
    for v in rows:
        name='缓存沿用' if v['cached'] else '沿用' if v['policy']=='fixed' else '重抽'
        lines.append(f"|{v['group']} / {v['scene']} @{v['start']}|{v['seed']}|{name} 1/{v['budget']}|{v['fps']:.2f}|{fmt(v['ordinary_rpe_deg'],3)} / {fmt(v['all_rpe_deg'],3)}|{fmt(v['ordinary_rpe_m'],4)} / {fmt(v['all_rpe_m'],4)}|{fmt(v['ate_m'],4)}|{fmt(v['f1_pct'],2)}|")
    if not rows:lines+=['','等待首个已评分部署片段。']
    replace(output/'deployment.md','\n'.join(lines)+'\n')
    return len(rows)


def queue_stopped():
    path=OUT/'status.json'
    if path.exists() and read(path).get('phase','').startswith(('finished','stopped','error')):return True
    return subprocess.run(['tmux','has-session','-t','=ling_spatial_512'],capture_output=True).returncode!=0


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--watch',type=int,default=0,metavar='SECONDS')
    parser.add_argument('--deploy-only',action='store_true')
    parser.add_argument('--bootstrap',type=int,default=5000)
    opt=parser.parse_args()
    if opt.watch<0 or opt.bootstrap<2: raise ValueError('Invalid monitoring or bootstrap setting')
    output=OUT/'temporal_mask';output.mkdir(parents=True,exist_ok=True)
    current=None
    while True:
        if opt.deploy_only:
            source=OUT/'metrics.csv'
            nxt=source.stat().st_mtime_ns if source.exists() else -1
            if current!=nxt:
                state={'rows':deployment(output)}
        else:
            nxt=signature()
            if current!=nxt:
                seen=collect(output,opt.bootstrap)
                state=dict(completed=sorted('/'.join(pair) for pair in seen),
                           missing=sorted('/'.join((f,s)) for f in FAMILIES for s in SCENES if (f,s) not in seen))
            if not opt.watch:deployment(output)
        current=nxt
        complete=not opt.deploy_only and not state['missing']
        stopped=bool(opt.watch) and queue_stopped()
        status='complete' if complete else 'main_queue_stopped' if stopped else 'watching' if opt.watch else 'refreshed'
        replace(output/('deploy_status.json' if opt.deploy_only else 'status.json'),json.dumps(dict(status=status,**state),indent=2)+'\n')
        if not opt.watch or complete or stopped: break
        time.sleep(opt.watch)


if __name__=='__main__':
    main()
