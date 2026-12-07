"""Freeze geometry-based layouts on development data, then evaluate locked comparisons."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import mean, median
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/lingbot_block_interactions'
DEVELOP = ('7scenes/office','7scenes/fire_seq-03','kitti/09','vbr/diag_train0_processed_aligned')
CONFIRM = ('7scenes/chess_seq-03','7scenes/redkitchen_seq-03','7scenes/pumpkin_seq-07','kitti/07','kitti/00','vbr/colosseo_train0_processed_aligned')
STRUCTURAL = [(9,10),(23,24),(37,38),(9,11),(22,24),(37,39),(9,37),(10,38),(15,34)]


def persisted(path, value, frozen=False):
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n'
    if frozen and path.exists():
        if path.read_text() != data:
            raise ValueError(f'Frozen selection changed: {path}')
        return
    with NamedTemporaryFile('w',dir=path.parent,delete=False) as f:
        f.write(data)
        tmp=Path(f.name)
    tmp.replace(path)


def read_tables(out, scenes, groups):
    split = 'dev' if scenes==DEVELOP else 'confirm'
    by_scene={sc:{} for sc in scenes}
    with (out/'per_clip.csv').open() as f:
        for r in csv.DictReader(f):
            if r['split']!=split or r['scene'] not in by_scene or r['group'] not in groups:
                continue
            key=tuple(json.loads(r['blocks']))
            by_scene[r['scene']][key]=r
    return by_scene


def scales(scene):
    indoor=scene.startswith('7scenes/')
    metrics={'gt_key_rot_deg':.30,'gt_key_trans_m':.02 if indoor else .20}
    if indoor:
        metrics.update(gt_depth_absrel_pct=2.,covis_cm=2.)
    return metrics


def signed_deltas(data,scene,blocks):
    r=data[scene][blocks]
    native=data[scene][()]
    assert native['raw_ids']==r['raw_ids'] and int(native['n'])==int(r['n'])==24,(r['arm'],scene)
    result={k:float(r[k])-float(native[k]) for k in scales(scene)}
    if not all(math.isfinite(v) for v in result.values()):
        raise ValueError(f'Nonfinite geometry: {blocks}, {scene}')
    return result


def scene_risk(data,scene,blocks):
    sg=signed_deltas(data,scene,blocks)
    return mean(max(0.,sg[k]/tol) for k,tol in scales(scene).items())


def risk(data,blocks):
    return mean(scene_risk(data,s,blocks) for s in data)


def digest(data,layouts):
    rows=[(s,list(b),data[s][b]['raw_ids'],signed_deltas(data,s,b))
          for s in sorted(data) for b in sorted(layouts)]
    return hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()


def pair_freeze(out):
    dev=read_tables(out,DEVELOP,{'native','single'})
    singles={(i,):risk(dev,(i,)) for i in range(1,49)}
    ranks=[sorted(range(p,49,2),key=lambda i:(singles[i,],i)) for p in (1,2)]
    pool=sorted(ranks[0][:5]+ranks[1][:5])
    pairs=sorted(set(itertools.combinations(pool,2))|set(STRUCTURAL))
    persisted(out/'pair_selection.json',{'pool':pool,'ranks':ranks,
        'structural':STRUCTURAL,'single_risks':{str(i):singles[i,] for i in range(1,49)},
        'dev_only_sha256':digest(dev,[(),*singles])},True)
    persisted(out/'dev_pairs.json',pairs,True)
    print(f'{len(pairs)} development pairs, pool {pool}')
    return pool,pairs


def focus_pairs(pool,pairs,singles,risks,chosen):
    eligible=list(itertools.combinations(pool,2))
    addition=lambda p:singles[p[0]]+singles[p[1]]
    interaction=lambda p:risks[p]-addition(p)
    pos=min(eligible,key=lambda p:(-interaction(p),p))
    neg=min((p for p in eligible if p!=pos),key=lambda p:(interaction(p),p))
    selected=[pos,neg]
    for src in (pos,neg):
        same_count=[p for p in eligible if p not in selected and sum(i%2 for i in p)==sum(i%2 for i in src)]
        sel=min(same_count,key=lambda p:(abs(addition(p)-addition(src)),p))
        selected.append(sel)
    edges=set()
    for arms in chosen.values():
        a,b=arms['single'],arms['interaction']
        edges|=set(itertools.combinations(a,2))^set(itertools.combinations(b,2))
    edges-=set(selected)
    extra=min(edges,key=lambda p:(-abs(interaction(p)),p)) if edges else (23,24)
    selected.append(extra)
    return list(dict.fromkeys(selected))


def multi_freeze(out):
    pool,pairs=pair_freeze(out)
    dev=read_tables(out,DEVELOP,{'native','single','pair'})
    rs={p:risk(dev,p) for p in pairs}
    single={i:risk(dev,(i,)) for i in pool}
    layouts={}
    complete=[]
    for k in (4,8):
        ranked=[]
        odd=[p for p in pool if p%2]
        even=[p for p in pool if not p%2]
        for a,b in itertools.product(itertools.combinations(odd,k//2),itertools.combinations(even,k//2)):
            layout=tuple(sorted(a+b))
            s=sum(single[i] for i in layout)
            edges=itertools.combinations(layout,2)
            residual=sum(rs[i,j]-single[i]-single[j] for i,j in edges)
            cost=s+residual/(2*(k-1))
            ranked.append(dict(blocks=layout,single=s,interaction=cost))
        assert len(ranked)==(100 if k==4 else 25)
        layouts[str(k)]={method:min(ranked,key=lambda row:(row[method],row['blocks']))['blocks']
                         for method in ('single','interaction')}
        complete+=ranked
    focus=focus_pairs(pool,pairs,single,rs,layouts)
    candidates=sorted({c for row in layouts.values() for c in row.values()})
    persisted(out/'layout_selection.json',{'pool':pool,'by_budget':layouts,'focus_pairs':focus,
        'candidate_scores':complete,'dev_only_sha256':digest(dev,[(),*[(b,) for b in pool],*pairs])},True)
    persisted(out/'focus_pairs.json',focus,True)
    persisted(out/'confirm_pairs.json',pairs,True)
    persisted(out/'confirm_multi.json',candidates,True)
    print('frozen layouts:',layouts,'focus edges:',focus)
    return layouts,pairs


def assess(out):
    chosen=json.loads((out/'layout_selection.json').read_text())
    layouts=chosen['by_budget']
    lines=['# 冻结布局的几何验证','','48 个物理 block 中，按开发集的单删风险选出 5 个帧内和 5 个全局 block。两种选择器使用同一个候选池，四删只从 100 个 2+2 布局中选，八删只从 25 个 4+4 布局中选。下表按 24 个同帧普通帧、每个场景相同权重计算；完整关键帧与历史相同。R 衡量原版真值误差的恶化，越低越好。','',
           '| 分组 | 预算 | 按单层排序 | 考虑双层交互 | 单层排序 R | 交互 R | 风险下降 | 交互严格改善片段数 |',
           '|---|---:|---|---|---:|---:|---:|---:|']
    detail=[]
    for label,scenes in [('dev',DEVELOP),('confirm',CONFIRM)]:
        data=read_tables(out,scenes,{'native','single','pair','multi'})
        summary={}
        for k,methods in layouts.items():
            a=tuple(methods['single'])
            b=tuple(methods['interaction'])
            sr=[scene_risk(data,s,a) for s in scenes]
            ir=[scene_risk(data,s,b) for s in scenes]
            wins=[s for s,first,second in zip(scenes,sr,ir) if first>second]
            reductions=[x-y for x,y in zip(sr,ir)]
            improvement=(mean(sr)-mean(ir))/mean(sr) if mean(sr)>0 else 0.
            summary[k]=dict(single_blocks=a,interaction_blocks=b,single_risk=mean(sr),
                interaction_risk=mean(ir),relative_reduction=improvement,win_scenes=wins,
                median_scene_reduction=median(reductions),improves_quality_rule=(len(wins)>=4 and len({s.split('/')[0] for s in wins})>=2 and improvement>=.1) if label=='confirm' else None,
                per_scene={s:dict(single=x,interaction=y,single_minus_interaction=x-y) for s,x,y in zip(scenes,sr,ir)})
            short=lambda bs:', '.join(map(str,bs))
            lines.append(f'| {"开发" if label=="dev" else "确认"} | {k} | {short(a)} | {short(b)} | {mean(sr):.4f} | {mean(ir):.4f} | {100*improvement:+.1f}% | {len(wins)}/{len(scenes)} |')
            if label=='confirm':
                for sc,x,y in zip(scenes,sr,ir):
                    ds=signed_deltas(data,sc,a)
                    di=signed_deltas(data,sc,b)
                    dif={name:di[name]-vs for name,vs in ds.items()}
                    depth='—' if 'gt_depth_absrel_pct' not in dif else f"{dif['gt_depth_absrel_pct']:+.3f}"
                    surf='—' if 'covis_cm' not in dif else f"{dif['covis_cm']:+.3f}"
                    detail.append(f"| {k} | {sc} | {x:.3f} | {y:.3f} | {dif['gt_key_rot_deg']:+.3f} | {dif['gt_key_trans_m']:+.4f} | {depth} | {surf} |")
        persisted(out/f'{label}_layout_risk.json',summary)
        print(label,[(k,round(v['single_risk'],4),round(v['interaction_risk'],4)) for k,v in summary.items()])
    lines+=['','## 确认片段的原始量','',
        '最后四列为交互方案减去单删排序方案，负值表示交互方案真值误差较低。相对运动参照最近的原版提交关键帧，表面分歧在真值筛选的共视点上计算。','',
        '| 预算 | 片段 | 单层排序 R | 交互 R | 旋转差 ° | 平移差 m | 深度 AbsRel 差，百分点 | 共视分歧差 cm |',
        '|---:|---|---:|---:|---:|---:|---:|---:|',*detail,'',
        '主预算为 4 块，8 块为补充。几何规则要求确认平均风险至少降低 10%，在至少四个确认片段严格更好并覆盖至少两个数据集。比较同耗时还要求各自直接运行的平均模型时延相差不超过 3%。几何输入为每片段均匀选取的普通帧，不能直接推断长序列精度。']
    (out/'layout_geometry.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['pairs','layouts','assess'])
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args()
    try:
        {'pairs':pair_freeze,'layouts':multi_freeze,'assess':assess}[args.stage](args.out)
    except KeyError as exc:
        p.exit(2,f'Missing scored scene, metric, or layout for requested phase: {exc}\n')
