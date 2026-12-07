"""Confirm the preselected interactions on all held-out clips, retaining signed truth endpoints."""
import csv
import itertools
import json
import statistics
from pathlib import Path
from tempfile import NamedTemporaryFile
from select_layouts import (OUT, DEVELOP, CONFIRM, STRUCTURAL, read_tables, scene_risk,
                            signed_deltas, persisted)


def write_csv(path, rows):
    with NamedTemporaryFile('w',dir=path.parent,delete=False) as io:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        w=csv.DictWriter(io,fields)
        w.writeheader();w.writerows(rows)
        tmp=Path(io.name)
    tmp.replace(path)


def spearman(a,b):
    def ranks(vector):
        rank={}
        start=1
        for value,group in itertools.groupby(sorted(vector)):
            count=sum(1 for _ in group)
            rank[value]=start+(count-1)/2
            start+=count
        return [rank[x] for x in vector]
    x,y=ranks(a),ranks(b)
    if len(set(x))<2 or len(set(y))<2:
        return None
    return statistics.correlation(x,y)


def scores(out=OUT):
    decision=json.loads((out/'layout_selection.json').read_text())
    pairs=[tuple(x) for x in json.loads((out/'confirm_pairs.json').read_text())]
    pool_edges=set(itertools.combinations(decision['pool'],2))
    focus={tuple(p):i+1 for i,p in enumerate(decision['focus_pairs'])}
    by_clip=[]
    for split,scenes in [('dev',DEVELOP),('confirm',CONFIRM)]:
        d=read_tables(out,scenes,{'native','single','pair'})
        for a,b in pairs:
            for sc in scenes:
                ca,cb=scene_risk(d,sc,(a,)),scene_risk(d,sc,(b,))
                p=scene_risk(d,sc,(a,b))
                da,db,dp=[signed_deltas(d,sc,blocks) for blocks in [(a,),(b,),(a,b)]]
                row=dict(split=split,scene=sc,a=a,b=b,focus=focus.get((a,b),''),
                         in_pool=(a,b) in pool_edges,in_fixed_structure=(a,b) in STRUCTURAL,
                         single_a=ca,single_b=cb,additive=ca+cb,pair=p,interaction=p-ca-cb)
                for key in dp:
                    row[key+'_single_a_delta']=da[key];row[key+'_single_b_delta']=db[key]
                    row[key+'_pair_delta']=dp[key];row[key+'_signed_residual']=dp[key]-da[key]-db[key]
                by_clip.append(row)
    pairwise=[]
    for a,b in pairs:
        row=dict(a=a,b=b,focus=focus.get((a,b),''),in_pool=(a,b) in pool_edges,
                 in_fixed_structure=(a,b) in STRUCTURAL)
        per=[x for x in by_clip if (x['a'],x['b'])==(a,b)]
        for split in ('dev','confirm'):
            sub=[r for r in per if r['split']==split]
            for key in ('single_a','single_b','pair','additive','interaction',
                        'gt_key_rot_deg_signed_residual','gt_key_trans_m_signed_residual',
                        'gt_depth_absrel_pct_signed_residual','covis_cm_signed_residual'):
                row[split+'_'+key]=statistics.mean(r[key] for r in sub if key in r)
            row[split+'_positive_interaction_scenes']=sum(r['interaction']>0 for r in sub)
        pairwise.append(row)
    write_csv(out/'pair_risk_by_clip.csv',by_clip);write_csv(out/'pair_replication.csv',pairwise)
    summary={}
    for label,sub in [('pool_only',[r for r in pairwise if r['in_pool']]),('all',pairwise)]:
        item=dict(edges=len(sub))
        for field in ('interaction','pair','gt_key_rot_deg_signed_residual','gt_key_trans_m_signed_residual',
                         'gt_depth_absrel_pct_signed_residual','covis_cm_signed_residual'):
            a=[r['dev_'+field] for r in sub];b=[r['confirm_'+field] for r in sub]
            item[field]=dict(rho=spearman(a,b),
                    same_sign=sum((x>0)==(y>0) and x!=0 and y!=0 for x,y in zip(a,b)))
        summary[label]=item
    persisted(out/'pair_replication_summary.json',summary)
    lines=['# 双删交互在不同片段上的复现','',
           '开发 4 段、确认 6 段；各组内按片段等权平均后，以 block 对为单位计算两组的 Spearman 排序相关和严格同号数。候选池 45 对用于布局选择，另外 8 对是未在池内的固定结构探针。表内数值是多个层对的排序一致程度，不是独立序列数。','',
           '| 量 | 候选池相关 | 候选池同号 | 全部相关 | 全部同号 |',
           '|---|---:|---:|---:|---:|']
    for field,label in [('interaction','风险交互 R(AB)−R(A)−R(B)'),('gt_key_rot_deg_signed_residual','关键帧相对 GT 旋转误差增量的非加性'),('gt_key_trans_m_signed_residual','关键帧相对 GT 平移误差增量的非加性'),('gt_depth_absrel_pct_signed_residual','室内深度 AbsRel 增量的非加性'),('covis_cm_signed_residual','室内共视分歧增量的非加性')]:
        lo,all_=summary['pool_only'],summary['all']
        fmt=lambda v:'—' if v is None else f'{v:.3f}'
        lines.append(f"| {label} | {fmt(lo[field]['rho'])} | {lo[field]['same_sign']}/{lo['edges']} | {fmt(all_[field]['rho'])} | {all_[field]['same_sign']}/{all_['edges']} |")
    lines+=['','## 在开发阶段冻结的五个代表层对','',
            '| 层对 | 开发：单删和 | 开发：实测 | 开发：剩余 | 确认：单删和 | 确认：实测 | 确认：剩余 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for r in sorted([v for v in pairwise if v['focus']],key=lambda x:x['focus']):
        values=(r[split+'_'+metric] for split in ('dev','confirm') for metric in ('additive','pair','interaction'))
        lines.append(f"| {r['a']} + {r['b']} | "+' | '.join(f'{x:.4f}' for x in values)+' |')
    lines+=['','有符号误差的剩余按同片段逐指标计算 δ(AB)−δ(A)−δ(B)，并未取正部。加入各单删相机扰动后重新算几何误差，还可能解释其中一部分非加性；该表不能将误差函数曲率与网络表征交互直接区分。不同层对共享 block 和视频片段，不使用把每个层对当作独立观测的显著性检验。']
    (out/'pair_replication.md').write_text('\n'.join(lines)+'\n')
    print(summary['pool_only'])

if __name__=='__main__':
    scores()
