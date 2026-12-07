"""CPU-only, paired study of which old K/V token survives each spatial cell."""
import csv
import fcntl
import io
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/lingbot_history_identity'
sys.path.insert(0, str(ROOT/'experiments/lingbot_spatial_recompute'))
import score_runs
sys.path.insert(0, str(ROOT/'baseline/lingbot-map-v2/lingbot_map2/utils'))
from load_fn import uniform_keyframe_ids

SCENES = ('7scenes/office', '7scenes/chess_seq-03', '7scenes/redkitchen_seq-03')
POLICIES = ('native', 'unique', 'redundant', 'shuffle')
PAIRS = (('unique','redundant'), ('unique','shuffle'), ('redundant','shuffle'))
MEASURES = {'rotation_to_native_deg': '相对原版旋转 °',
            'depth_to_native_pct': '相对原版深度 %',
            'gt_rpe_deg': '相邻帧旋转对 GT °',
            'gt_depth_absrel_pct': '深度对 GT AbsRel %'}


def read(path):
    return json.loads(path.read_text())


def write_csv(name, rows, basic_fields):
    stream = io.StringIO()
    fields = list(dict.fromkeys([*basic_fields, *(k for r in rows for k in r)]))
    writer = csv.DictWriter(stream,fields)
    writer.writeheader()
    writer.writerows(rows)
    score_runs.atom(OUT/name,stream.getvalue())


def mask_file(scene):
    archive=OUT/'masks'/(scene.split('/')[-1]+'.npz')
    return archive if archive.is_file() else None


def frame_context(scene, meta):
    ids = np.asarray(meta['raw_ids'])
    warm = int(meta['warmup_start'])
    root = score_runs.OFFICIAL if '_seq-' in scene else score_runs.BASE
    manifest = read(root/'data'/scene/'manifest.json')
    keys = set(uniform_keyframe_ids(manifest['frames'],prefix=8))
    committed = sorted(set(range(warm,warm+8)) | {k for k in keys if warm <= k <= ids[-1]})
    previous = np.searchsorted(committed, ids)
    key_mask = np.isin(ids,committed)
    assert set(ids[key_mask])==set(meta['commit_ids'])
    assert np.all(previous>=8) and np.all(np.diff(ids)==1)

    archive = mask_file(scene)
    differs = {}
    if archive is not None:
        with np.load(archive, allow_pickle=False) as m:
            raw = np.asarray(m['ids']).reshape(-1)
            u,r = m['unique'],m['redundant']
            assert u.shape==r.shape and len(u)==len(raw) and len(set(raw.tolist()))==len(raw)
            # Compare like 2x2 cells, even if an archive stores patch IDs out of order.
            def by_cell(arr):
                cells=(arr//64)*16+(arr%32)//2
                order=np.argsort(cells,axis=1)
                assert np.all(np.take_along_axis(cells,order,axis=1)==np.arange(144))
                return np.take_along_axis(arr,order,axis=1)
            u,r=by_cell(u),by_cell(r)
            differs = dict(zip(raw.tolist(),(u!=r).reshape(len(raw),-1).mean(axis=1)))
    active = (~key_mask) & (previous>=9)
    changed = np.zeros(len(ids),dtype=bool)
    diff_fraction = np.full(len(ids),np.nan)
    for i in np.flatnonzero(active):
        # Eight anchors are retained intact. With recent=1, the current transient
        # page stays dense. The last 63 post-prefix committed pages can be sampled.
        n = int(previous[i])
        old = committed[max(8,n+1-64):n]
        if archive is not None:
            missing = [k for k in old if k not in differs]
            if missing:
                raise ValueError(f'{scene}: no masks for eligible old frames {missing[:5]}, see {archive}')
            diff_fraction[i] = np.mean([differs[k] for k in old])
            changed[i] = diff_fraction[i]>0
    return dict(ids=ids,key=key_mask,interval=np.asarray(committed)[previous-1],eligible=active,
                changed=changed,archive=archive,mask_mean=diff_fraction)


def actual_raw_ids(stats):
    if isinstance(stats,dict):
        if 'applied_raw_ids' in stats:
            return set(map(int,stats['applied_raw_ids']))
        for item in stats.values():
            found=actual_raw_ids(item)
            if found is not None:
                return found
    return None


def paired_values(path, native_path, c):
    pose = np.load(path/'poses.npy')
    ref = np.load(native_path/'poses.npy')
    assert pose.shape == ref.shape
    ids,key = c['ids'],c['key']
    sample=np.load(path/'depth_samples.npz')
    base=np.load(native_path/'depth_samples.npz')
    assert np.array_equal(sample['ids'],base['ids'])
    indices = np.asarray(sample['ids'])-ids[0]
    assert np.all(ids[indices]==sample['ids'])
    z,native_z = sample['depth'].astype(float),base['depth'].astype(float)
    assert np.all(np.isfinite(z)) and np.all(z>0) and np.all(np.isfinite(native_z)) and np.all(native_z>0)
    rel_rot = Rotation.from_matrix(ref[:,:3,:3]).inv()*Rotation.from_matrix(pose[:,:3,:3])
    native_angle = np.degrees(rel_rot.magnitude())
    native_depth = np.full(ids.shape,np.nan)
    native_depth[indices] = (100*np.abs(z-native_z)/native_z).reshape(len(indices),-1).mean(1)

    scene=read(path/'meta.json')['sequence']
    gt,_=score_runs.targets(scene,tuple(ids.tolist()))
    *_,rr=score_runs.pose_score(pose,gt)
    gt_angle = np.r_[np.nan,rr]
    dep,_=score_runs.truth_cloud(scene,tuple(ids.tolist()),tuple(sample['ids'].tolist()))
    scale,_,_=score_runs.sim3(pose[key,:3,3],gt[key,:3,3])
    good=dep>0
    pixel_error=np.divide(100*np.abs(scale*z-dep),dep,out=np.zeros_like(z),where=good)
    valid=good.sum(axis=(1,2))
    gt_depth=np.full(ids.shape,np.nan)
    gt_depth[indices] = np.divide(pixel_error.sum(axis=(1,2)),valid,
                                  out=np.full(len(valid),np.nan),where=valid>0)
    sample.close()
    base.close()
    return dict(rotation_to_native_deg=native_angle,depth_to_native_pct=native_depth,
                gt_rpe_deg=gt_angle,gt_depth_absrel_pct=gt_depth),pose[key].tobytes()==ref[key].tobytes()


def bootstrap(a,b,frame_mask,intervals):
    ok=frame_mask & np.isfinite(a) & np.isfinite(b)
    if not np.any(ok):
        return dict(frames=0,intervals=0,mean_delta=None,ci_low=None,ci_high=None)
    unique,groups=np.unique(intervals[ok],return_inverse=True)
    count=np.bincount(groups)
    sums=np.bincount(groups,weights=a[ok]-b[ok])
    if len(unique)>1:
        rng=np.random.default_rng(20261204)
        pick=rng.integers(0,len(unique),size=(4000,len(unique)))
        draws=sums[pick].sum(axis=1)/count[pick].sum(axis=1)
        low,high=map(float,np.percentile(draws,[2.5,97.5]))
    else:
        low=high=None
    return dict(frames=int(ok.sum()),intervals=len(unique),mean_delta=float(sums.sum()/count.sum()),
                ci_low=low,ci_high=high)


def values_for_scene(scene):
    folders = {name:OUT/'runs/clips'/name/scene for name in POLICIES}
    native=folders['native']
    if not (native/'meta.json').is_file():
        return [],[]
    ref=read(native/'meta.json')
    c=frame_context(scene,ref)
    diagnostics={}
    data=[]
    actual={}
    for name,path in folders.items():
        if not (path/'meta.json').is_file():
            continue
        meta=read(path/'meta.json')
        for f in ('sequence','raw_ids','commit_ids','warmup_start'):
            assert meta[f]==ref[f], (name,scene,f)
        qpath=path/'spatial_quality.json'
        q=read(qpath) if qpath.is_file() and qpath.stat().st_mtime_ns >= (path/'meta.json').stat().st_mtime_ns else score_runs.score(path)
        arr,same=paired_values(path,native,c)
        diagnostics[name]=arr
        applied=actual_raw_ids(meta.get('tracking_stats',{}))
        logged=None if applied is None else np.isin(c['ids'],list(applied))
        actual[name]=logged
        if logged is not None and np.any(logged & ~c['eligible']):
            raise ValueError(f'{name} {scene}: reads recorded outside eligibility')
        exposed=c['eligible'] if logged is None else logged
        record=dict(**q,native_key_poses_bit_identical=same,
                    eligible_ordinary=int(c['eligible'].sum()),logged_applied_ordinary=None if logged is None else int(logged.sum()),
                    different_identity_ordinary=int(c['changed'].sum()) if c['archive'] else None,
                    mean_changed_cell_fraction_among_active_old_pages=float(np.nanmean(c['mask_mean'])) if np.isfinite(c['mask_mean']).any() else None)
        for scope,mask in [('ordinary',~c['key']),('before_old_cache',~c['key']&~c['eligible']),('with_old_cache',exposed),
                           ('different_identity',exposed & c['changed'])]:
            for measure,x in arr.items():
                ok=mask & np.isfinite(x)
                record[f'{scope}_{measure}']=float(x[ok].mean()) if ok.any() else None
        data.append(record)
    contrasts=[]
    for left,right in PAIRS:
        if left not in diagnostics or right not in diagnostics:
            continue
        shared=c['eligible'].copy()
        for k in (left,right):
            if actual[k] is not None:
                shared &= actual[k]
        # Same set across all three comparisons wherever the two directed oracle
        # policies could induce distinct reads. Fall back to raw eligibility until masks arrive.
        scope='different_identity' if c['archive'] else 'old_cache_eligible'
        if c['archive']:
            shared &= c['changed']
        for measure in MEASURES:
            res=bootstrap(diagnostics[left][measure],diagnostics[right][measure],shared,c['interval'])
            contrasts.append(dict(scene=scene,left=left,right=right,scope=scope,measure=measure,**res))
    return data,contrasts


def pretty(value,places=3):
    return '—' if value is None else f'{value:.{places}f}'


def main():
    score_runs.OUT=OUT
    score_runs.OFFICIAL=ROOT/'outputs/lingbot_pruning_guided/inputs'
    rows,pairs=[],[]
    for scene in SCENES:
        r,p=values_for_scene(scene)
        rows.extend(r)
        pairs.extend(p)
    write_csv('metrics.csv',rows,('scene','policy','frames','fps','io_fps','ate_m','rpe_rotation_deg',
                                  'f1_5cm_pct','native_key_poses_bit_identical'))
    write_csv('paired_intervals.csv',pairs,('scene','left','right','scope','measure','frames','intervals',
                                            'mean_delta','ci_low','ci_high'))
    text=['# 旧帧 K/V 代表点身份的配对诊断','',
          f'已完成 {len(rows)}/12 个片段配置。每段使用 64 帧预热，之后连续评测 192 帧。每帧使用原生分辨率和原读出头，逐片段复核关键帧索引。',
          '', '| 房间 | 策略 | 推理 FPS | 含读图 FPS | ATE cm ↓ | 相邻帧旋转 RPE ° ↓ | F1@5cm % ↑ | 普通帧相对原版旋转 ° ↓ | 普通帧相对原版深度 % ↓ | 关键帧位姿逐字节相同 |',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for r in rows:
        text.append(f"| {r['scene'].split('/')[-1]} | {r['policy']} | {r['fps']:.2f} | {r['io_fps']:.2f} | {100*r['ate_m']:.3f} | {r['rpe_rotation_deg']:.4f} | {r['f1_5cm_pct']:.2f} | {pretty(r['ordinary_rotation_to_native_deg'],4)} | {pretty(r['ordinary_depth_to_native_pct'],4)} | {'是' if r['native_key_poses_bit_identical'] else '否'} |")
    text.extend(['','| 房间 | 可读旧页的普通帧 | 存在不同代表点的普通帧 | 活跃旧页中代表点不同的格子 |',
                 '|---|---:|---:|---:|'])
    for r in rows:
        if r['policy']=='native':
            fraction=r['mean_changed_cell_fraction_among_active_old_pages']
            freq='—' if fraction is None else f'{100*fraction:.1f}%'
            text.append(f"| {r['scene'].split('/')[-1]} | {r['eligible_ordinary']} | {pretty(r['different_identity_ordinary'],0)} | {freq} |")
    text.extend(['','## 代表点选择的有效对照','',
                 '比较 unique 减 redundant、unique 减 shuffle、redundant 减 shuffle。每个房间只使用两项策略均适用的同一批普通帧。找到选点文件时，还要求至少一页旧缓存中 unique 与 redundant 真正选了不同的点。深度只计算实际保存的固定采样像素。负值表示左侧策略的误差更小。','',
                 '| 对照（左减右） | 指标 | office | chess | redkitchen | 左侧误差更小的房间 |',
                 '|---|---|---:|---:|---:|---:|'])
    for a,b in PAIRS:
        for m,label in MEASURES.items():
            selected={p['scene']:p for p in pairs if (p['left'],p['right'],p['measure'])==(a,b,m) and p['mean_delta'] is not None}
            if not selected:
                continue
            cells=[pretty(selected[s]['mean_delta'],4) if s in selected else '—' for s in SCENES]
            wins=sum(x['mean_delta']<0 for x in selected.values())
            text.append('| '+' | '.join([f'{a} − {b}',label,*cells,f'{wins}/{len(selected)}' if selected else '—'])+' |')
    text.extend(['', '均值按帧等权。对每条片段内相邻关键帧之间的观测作为一组，配对重采样 4,000 次，条件 95% 区间与有效帧数见 paired_intervals.csv。指标 CSV 区分存在可替换老帧前、后与 unique/redundant 真实不同的三种情况。短片段内的区间只能描述这段轨迹的波动。三间房各一个片段，无法估计跨场景泛化。','',
                 'ATE/RPE 复用既有位姿评测。F1 沿用片段协议，用关键帧中心做 Sim(3) 对齐，并使用固定像素采样。对原版位姿的角距离直接在同一初始化坐标系计算；相对原版的深度误差为同一像素的绝对差除以原预测深度。真值驱动的选点只用于研究诊断，表中推理 FPS 使用事先生成的选点。'])
    score_runs.atom(OUT/'report.md','\n'.join(text)+'\n')
    print(f'{len(rows)}/12 clip-policy runs, {len(pairs)} paired measurements',flush=True)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.score.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()
