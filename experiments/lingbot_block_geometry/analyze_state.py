"""Preregistered same-block comparisons of input spatial structure and skip sensitivity."""
import csv
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/lingbot_block_geometry'
DEV = {'7scenes/office','7scenes/fire_seq-03','kitti/09','vbr/diag_train0_processed_aligned'}
PRIMARY = 'pre_spatial'
CONTROLS = ['pre_spatial_shuffled','patch_rel_rms']
TARGETS = ['gt_key_rot_delta_deg','rotation_shift_deg','covis_delta_cm','covis_displacement_cm']
PRIMARY_BLOCK = 24


def put(name, rows):
    path = OUT/name
    names = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as f:
        w = csv.DictWriter(f,names)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def parse(rows, key):
    return np.array([float(r[key]) if key in r and r[key] != '' else np.nan for r in rows])


def paired_records():
    frames = OUT/'per_frame.csv'
    if not frames.exists():
        return {}
    with frames.open() as f:
        by = {(r['scene'], int(r['block']), int(r['raw_id'])):r for r in csv.DictReader(f) if int(r['block']) and not int(r['is_key'])}
    groups = defaultdict(list)
    for trace in sorted((OUT/'runs/clips/native').glob('*/*/trace.npz')):
        scene = str(trace.parent.relative_to(OUT/'runs/clips/native'))
        with np.load(trace,allow_pickle=False) as t:
            cols=[v.decode() if isinstance(v,bytes) else str(v) for v in t['fields']]
            ids,bs,m = t['ids'],t['blocks'],t['metrics']
            assert m.shape == (len(ids),len(bs),len(cols))
            for j,frame in enumerate(ids):
                for k,b in enumerate(bs):
                    src=by.get((scene,int(b),int(frame)))
                    if src is not None:
                        groups[scene,int(b)].append({**src, **dict(zip(cols,m[j,k]))})
    return groups


def residual_rank(y,controls):
    if not len(y):
        return y
    rank=rankdata(y)
    design=np.column_stack([np.ones(len(y))]+[rankdata(c)-.5*(len(y)+1) for c in controls])
    return rank-design@np.linalg.lstsq(design,rank,rcond=None)[0]


def coefficient(x,y,controls):
    mask=np.isfinite(x)&np.isfinite(y)
    for v in controls:
        mask &= np.isfinite(v)
    n=mask.sum()
    if n < 12:
        return np.nan
    xr=residual_rank(x[mask],[v[mask] for v in controls])
    yr=residual_rank(y[mask],[v[mask] for v in controls])
    norm=np.linalg.norm(xr)*np.linalg.norm(yr)
    return float(xr@yr/norm) if norm>1e-7 else np.nan


def match(rows):
    score=parse(rows,PRIMARY)
    delta=parse(rows,'patch_rel_rms')
    age=parse(rows,'age')
    history=parse(rows,'history_count')
    low,high=np.quantile(score,[1/3,2/3])
    if high<=low:
        return []
    lo=np.where(score<=low)[0]
    hi=np.where(score>=high)[0]
    dlog=np.abs(np.log(delta[lo,None]/delta[None,hi]))
    dh=np.abs(history[lo,None]-history[None,hi])
    valid=(age[lo,None]==age[None,hi])&(dh<=8)&(dlog<=np.log(1.1))
    # Infeasible assigned pairs cost more than all feasible assignments together.
    cost=np.where(valid,dlog/np.log(1.1)+dh/8,4*len(rows))
    i,j=linear_sum_assignment(cost)
    pairs=[(lo[a],hi[b]) for a,b in zip(i,j) if valid[a,b]]
    assert len({a for pair in pairs for a in pair}) == 2*len(pairs)
    return pairs


def median(values):
    arr=np.array(values,dtype=float)
    return float(np.median(arr[np.isfinite(arr)])) if np.isfinite(arr).any() else np.nan


def display(x, digits=2):
    return f'{x:.{digits}f}' if np.isfinite(x) else '—'


def analyze():
    groups=paired_records()
    if not groups:
        print('Awaiting paired native traces and geometry scores')
        return
    metrics=[]; pairsout=[]
    for (scene,b),rows in sorted(groups.items()):
        split='dev' if scene in DEV else 'confirm'
        pairs=match(rows)
        for lo,hi in pairs:
            L,H=rows[lo],rows[hi]
            entry=dict(scene=scene,split=split,block=b,low_id=L['raw_id'],high_id=H['raw_id'],
                    age=L['age'],history_low=L['history_count'],history_high=H['history_count'],
                    rms_low=L['patch_rel_rms'],rms_high=H['patch_rel_rms'],
                    spatial_low=L[PRIMARY],spatial_high=H[PRIMARY])
            for name in TARGETS:
                a,c = parse([L,H],name)
                if np.isfinite(a+c):
                    entry.update({name+'_low':a,name+'_high':c,name+'_difference':c-a})
            pairsout.append(entry)
        for target in TARGETS:
            y=parse(rows,target)
            if np.isfinite(y).sum()<12:
                continue
            gap=median([y[hi]-y[lo] for lo,hi in pairs])
            finite_pairs=sum(np.isfinite(y[lo]+y[hi]) for lo,hi in pairs)
            for method in [PRIMARY,*CONTROLS]:
                x=parse(rows,method)
                cov=[parse(rows,c) for c in ('age','history_count')]
                if method!='patch_rel_rms':
                    cov.append(parse(rows,'patch_rel_rms'))
                metrics.append(dict(scene=scene,split=split,block=b,target=target,method=method,
                    n=int(np.isfinite(y).sum()),rho=coefficient(x,y,[]),partial=coefficient(x,y,cov),
                    npairs=finite_pairs if method==PRIMARY else 0,paired_difference=gap if method==PRIMARY and finite_pairs>=5 else np.nan))
    summaries=[]
    for b in sorted({v['block'] for v in metrics}):
        for target in TARGETS:
            for method in [PRIMARY,*CONTROLS]:
                members=[v for v in metrics if (v['block'],v['target'],v['method'])==(b,target,method)]
                train=[v for v in members if v['split']=='dev' and np.isfinite(v['partial'])]
                test=[v for v in members if v['split']=='confirm' and np.isfinite(v['partial'])]
                if not train:
                    continue
                dev_m=median([v['partial'] for v in train])
                sign=np.sign(dev_m)
                for v in train+test:
                    v['dev_sign']=int(sign);v['oriented_partial']=sign*v['partial']
                gaps=[sign*v['paired_difference'] for v in test if np.isfinite(v['paired_difference'])]
                summaries.append(dict(block=b,target=target,method=method,ndev=len(train),nconfirm=len(test),
                    dev_median=dev_m,dev_sign=int(sign),confirm_median_oriented=median([sign*v['partial'] for v in test]),
                    confirm_same_direction=sum(sign*v['partial']>0 for v in test),
                    matched_scenes=len(gaps),matched_same_direction=sum(v>0 for v in gaps),
                    matched_median_oriented=median(gaps)))
    if DEV.issubset({scene for (scene, _) in groups}):
        snapshot = [dict(block=r['block'], method=r['method'], target=r['target'], n=r['ndev'],
                         median=r['dev_median'], sign=r['dev_sign']) for r in summaries]
        frozen = OUT/'state_dev_signs.json'
        if frozen.exists():
            old = json.loads(frozen.read_text())
            if snapshot != old:
                raise ValueError('Development calibration has changed')
        else:
            frozen.write_text(json.dumps(snapshot,indent=2)+'\n')
    put('state_correlations.csv',metrics)
    put('state_pairs.csv',pairsout)
    put('state_summary.csv',summaries)
    make_report(summaries,metrics,pairsout)


def make_report(sums,metrics,pairs):
    lookup={(r['block'],r['target'],r['method']):r for r in sums}
    lines=['# 同一物理 block 的输入空间结构与跳算影响','',
           '分析规则在跳算结果前冻结，见同目录 state_protocol.md。每段只统计普通帧。下表的相关系数是各独立确认片段的中位数，方向取自开发片段。候选信号和置乱对照均已按距关键帧、历史提交数、原版实际更新幅度消除线性秩趋势。更新幅度自身只消除前两个变量。各方法分别冻结其开发方向。','',
           '| block | 标签 | 确认片段同向 | 空间结构 | 位置打乱 | 更新幅度 | 匹配支持/可评片段 |','|---:|---|---:|---:|---:|---:|---:|']
    labels={'gt_key_rot_delta_deg':'关键帧相对旋转对真值增量','rotation_shift_deg':'旋转相对原版偏移',
            'covis_delta_cm':'共视点分歧增量','covis_displacement_cm':'共视几何相对原版变化'}
    for (b,t,m),r in lookup.items():
        if m!=PRIMARY or t not in labels:
            continue
        z=[lookup.get((b,t,method),{}).get('confirm_median_oriented',np.nan) for method in [PRIMARY,*CONTROLS]]
        lines.append(f"| {b} | {labels[t]} | {r['confirm_same_direction']}/{r['nconfirm']} | "+' | '.join(display(v) for v in z)+f" | {r['matched_same_direction']}/{r['matched_scenes']} |")
    lines+=['','## 主要 block 24 的确认结果','',
            '| 标签 | 场景 | 有效帧 | 去混杂相关（原符号） | 开发方向 | 匹配对数 | 高减低差中位数（原符号） |',
            '|---|---|---:|---:|---:|---:|---:|']
    for v in metrics:
        if v['block']==PRIMARY_BLOCK and v['method']==PRIMARY and v['split']=='confirm':
            lines.append(f"| {labels[v['target']]} | {v['scene']} | {v['n']} | {display(v['partial'])} | {v.get('dev_sign','—')} | {v['npairs']} | {display(v['paired_difference'],3)} |")
    n={m['scene'] for m in metrics}
    lines+=['',f'当前共有 {len(n)} 个片段进入分析。位置打乱使用固定的随机置换，只检验这个空间汇总量在真实布局和该置乱下的差异。匹配结果要求同一片段、同一物理 block、同一关键帧间隔年龄、历史长度差不超过 8、更新幅度比不超过 1.10。逐帧匹配记录见 state_pairs.csv。不同 block 的结果复用同批视频帧，无法当作独立片段。']
    p=OUT/'state_report.md'; temp=p.with_suffix('.md.tmp');temp.write_text('\n'.join(lines)+'\n');temp.replace(p)
    print(f'{len(n)} scenes, {len(metrics)} correlations, {len(pairs)} matched pairs')


if __name__=='__main__':
    analyze()
