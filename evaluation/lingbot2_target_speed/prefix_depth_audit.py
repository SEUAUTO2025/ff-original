"""Fit frozen, per-scene depth readouts to paired predictions from the first eight arrivals only."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

import internal_report
import region_report as report


OUT = internal_report.OUT
ANCHOR_POLICY = 'bootstrap.response_384'
TARGETS = ('fast_region.uniform_384', ANCHOR_POLICY)
METHODS = ('raw', 'scalar', 'depth_dependent')


def fit(pred):
    teacher, student = (np.asarray(pred[f'{k}_depth'], dtype=float) for k in ('native', 'coarse'))
    if teacher.shape != (8, 36, 64) or student.shape != teacher.shape:
        raise ValueError('Expected eight 36×64 paired anchor depth maps')
    teacher_xyz, student_xyz = (np.asarray(pred[f'{k}_pose'], dtype=float)[:, :3, 3]
                                for k in ('native', 'coarse'))
    i, j = np.triu_indices(8, 1)
    dt, ds = (np.linalg.norm(x[i] - x[j], axis=1) for x in (teacher_xyz, student_xyz))
    valid = np.isfinite(dt) & np.isfinite(ds) & (dt > 0) & (ds > 0)
    use = valid & (dt >= np.median(dt[valid])) if valid.any() else valid
    result = dict(baseline_pairs=int(use.sum()), a=0., b=0., m=0., gauge=None, log_ratio_mad=None)
    if use.sum() < 6:
        return dict(result, fallback='insufficient_baselines')
    ratios = np.log(ds[use]/dt[use])
    gauge = float(np.exp(np.median(ratios)))
    mad = float(np.median(np.abs(ratios - np.median(ratios))))
    result.update(gauge=gauge, log_ratio_mad=mad)
    if mad > .15:
        return dict(result, fallback='unstable_baseline_ratios')
    has_depth = [np.isfinite(z) & (z > 0) for z in (teacher, student)]
    if any(not v.any() for v in has_depth):
        return dict(result, fallback='invalid_prefix_depth')
    excursions = [float(d[valid].max()/np.median(z[v]))
                  for d, z, v in zip((dt,ds),(teacher,student),has_depth)]
    result['largest_baseline_to_depth'] = excursions
    if min(excursions) < .005:
        return dict(result, fallback='insufficient_translation')
    offsets, centers, slopes = [], [], []
    for source, target in zip(student, teacher):
        ok = np.isfinite(source) & np.isfinite(target) & (source > 0) & (target > 0)
        if ok.sum() < 100:
            continue
        x = np.log(source[ok])
        y = np.log(gauge * target[ok]) - x
        offsets.append(np.median(y))
        centers.append(np.median(x))
        groups = np.array_split(np.argsort(x, kind='stable'), 4)
        xm = [np.median(x[g]) for g in groups]
        ym = [np.median(y[g]) for g in groups]
        candidates = [(ym[j]-ym[i])/(xm[j]-xm[i]) for i,j in combinations(range(4),2)
                      if xm[j]-xm[i] >= .06]
        if candidates:
            slopes.append(np.median(candidates))
    if len(centers) < 4:
        return dict(result, fallback='insufficient_depth_pairs')
    result.update(a=float(.5*np.clip(np.median(offsets),-.12,.12)),
                  b=float(.5*np.clip(np.median(slopes),-.12,.12)) if slopes else 0.,
                  m=float(np.median(centers)), frames=len(centers), fallback=None)
    return result


def apply(z, fit, method):
    if method == 'raw' or fit['fallback'] is not None:
        return z
    valid = np.isfinite(z) & (z > 0)
    out = z.astype(np.float64, copy=True)
    if method == 'scalar':
        delta = fit['a']
    elif method == 'depth_dependent':
        relative = np.clip(np.log(out[valid])-fit['m'], -1, 1)
        delta = np.clip(fit['a'] + fit['b']*relative, -.08, .08)
    else:
        raise ValueError(method)
    out[valid] *= np.exp(delta)
    return out


def score(seq, folder, coeff):
    # This is the evaluation boundary: fit() and apply() have no access to labels.
    meta, _, _, gt = report.clip_data(seq)
    for field in ('raw_ids','warmup_start','commit_ids'):
        if report.read(folder/'meta.json')[field] != meta[field]:
            raise ValueError(f'Mismatched {seq} {field}')
    poses = np.load(folder/'poses.npy').astype(float)
    rows = {}
    with np.load(folder/'depth_samples.npz') as payload, TemporaryDirectory() as tmp:
        for name in METHODS:
            if name == 'raw':
                candidate = folder
            else:
                candidate = Path(tmp)
                np.savez(candidate/'depth_samples.npz', depth=apply(payload['depth'],coeff,name),
                         ids=payload['ids'], intrinsics=payload['intrinsics'])
            absrel, f1, valid, expected = report.depth_metrics(seq,candidate,poses,meta,gt,True)
            if valid != expected:
                raise ValueError(f'Incomplete depth support: {valid}/{expected}')
            rows[name] = dict(absrel_percent=absrel, f1_percent=f1)
    return rows


def scan():
    store = OUT/'prefix_depth_results.json'
    protocol = (OUT/'prefix_depth_protocol.md').read_bytes()
    signature = sha256(protocol + Path(__file__).read_bytes()).hexdigest()
    old = report.read(store) if store.exists() else {}
    rows = old.get('rows',{}) if old.get('signature') == signature else {}
    lines = ['# 初始化八帧深度自校准结果','',
             '逐段使用 8 个已观测锚点的双分辨率预测拟合。每种方法复用同一分支的 256 帧轨迹与内参。AbsRel 统计普通帧，F1 统计全部采样帧，阈值为 5 cm。']
    heldout = list(report.read(internal_report.OFFICIAL/'clips.json'))
    groups = [('旧五段', internal_report.INDOOR,internal_report.REFERENCE_ROOT),
              ('新增四段',heldout,internal_report.OFFICIAL)]
    report.CLIPS.update(dict.fromkeys(internal_report.INDOOR[-2:], 'region_new'))
    report.CLIPS.update(dict.fromkeys(heldout, 'internal_official'))
    completed = 0
    for label, scenes, source in groups:
        report.BASE = source
        for policy in TARGETS:
            lines += ['',f'## {label} · {policy}','']
            selected = []
            for seq in scenes:
                root = report.RAW / report.CLIPS[seq]
                anchor = root/ANCHOR_POLICY/seq/'anchor_predictions.npz'
                target = root/policy/seq
                metas = [root/p/seq/'meta.json' for p in ('native',ANCHOR_POLICY,policy)]
                if any(not p.exists() for p in [anchor, *metas, target/'depth_samples.npz']):
                    continue
                key = f'{policy}/{seq}'
                stamps = [p.stat().st_mtime_ns for p in [anchor,*metas,target/'depth_samples.npz']]
                if key not in rows or rows[key]['stamps'] != stamps:
                    anchor_meta, target_meta = (report.read(p) for p in metas[1:])
                    if any(anchor_meta[k] != target_meta[k] for k in ('warmup_start','raw_ids','commit_ids')):
                        raise ValueError(f'Anchor source does not match {key}')
                    with np.load(anchor) as pred:
                        coeff = fit(pred)
                    rows[key] = dict(fit=coeff, scores=score(seq,target,coeff), stamps=stamps)
                    print(key,rows[key]['scores'],flush=True)
                selected.append((seq,rows[key]))
                completed += 1
            lines += [f'配对完成 {len(selected)}/{len(scenes)} 段。','']
            if selected:
                def pair(row, name):
                    return [row['scores'][name][m] for m in ('absrel_percent','f1_percent')]
                table = []
                for seq, value in selected:
                    fitinfo = value['fit']
                    metrics = [x for m in METHODS for x in pair(value,m)]
                    table.append([seq.split('/')[-1],*[f'{x:.3f}' for x in metrics],
                                  '—' if fitinfo['gauge'] is None else f"{fitinfo['gauge']:.3f}",
                                  f"{fitinfo['a']:.3f}",f"{fitinfo['b']:.3f}",fitinfo['fallback'] or '生效'])
                if len(selected)==len(scenes):
                    avg = [x for m in METHODS for x in np.mean([pair(v,m) for _,v in selected],axis=0)]
                    table.append(['等权均值',*[f'{x:.3f}' for x in avg],'','','',''])
                report.table(lines,['片段','原始 AbsRel↓','原始 F1↑','单系数 AbsRel↓','单系数 F1↑',
                                    '双系数 AbsRel↓','双系数 F1↑','单位换算','a','b','校准状态'],table)
        for cached in (report.clip_data,report.depth_grid,report.reference_cloud):
            cached.cache_clear()
    state = dict(signature=signature, expected=2*(len(heldout)+len(internal_report.INDOOR)),
                 completed=completed, rows=rows)
    internal_report.save(store, json.dumps(state,allow_nan=False,indent=2)+'\n')
    internal_report.save(OUT/'prefix_depth_results.md','\n'.join(lines)+'\n')
    return completed == state['expected']


if __name__ == '__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--monitor',action='store_true')
    args=parser.parse_args()
    while True:
        if scan() or not args.monitor:
            break
        done=lambda job,suite: (OUT/f'{job}.{suite}.status').exists() and (
            OUT/f'{job}.{suite}.status').read_text().strip() in ('complete','failed')
        if all(done(job,'internaltest') for job in ('native',ANCHOR_POLICY,TARGETS[0])) and done(ANCHOR_POLICY,'eight'):
            break
        time.sleep(30)
