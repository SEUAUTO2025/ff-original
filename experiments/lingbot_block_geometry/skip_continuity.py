"""Pairwise equal-marginal skip/execute interventions on already measured ordinary frames."""
import json
from pathlib import Path
import numpy as np
from score_geometry import OUT, make_scene, aligned, proper, rel_error, table

OUTDIR = OUT/'skip_continuity'


def evaluate(n, s, gt, indices, interval, rng):
    p=indices; q=p+1
    results={}
    groups, ix=np.unique(interval[p],return_inverse=True)
    ng=len(groups)
    for refname,ref in [('gt',gt),('native',n)]:
        errors={}
        for name,a,b in [('NN',n,n),('SS',s,s),('NS',n,s),('SN',s,n)]:
            errors[name]=rel_error(a[p],b[q],ref[p],ref[q])
        for j,metric in enumerate(('rotation_deg','translation_m')):
            es={name:np.asarray(v[j])**2 for name,v in errors.items()}
            for name,v in es.items():
                results[f'{refname}_{metric}_{name}']=float(np.sqrt(v.mean()))
            same=(es['NN']+es['SS'])/2
            switch=(es['NS']+es['SN'])/2
            r1,r2=np.sqrt(same.mean()),np.sqrt(switch.mean())
            delta=float(r2-r1)
            prefix=f'{refname}_{metric}_'
            results.update({prefix+'same':r1,prefix+'switch':r2,prefix+'difference':delta})
            if ng>=6:
                count=np.bincount(ix);agg0=np.bincount(ix,weights=same);agg1=np.bincount(ix,weights=switch)
                boot=rng.integers(0,ng,(2000,ng));total=count[boot].sum(1)
                dif=np.sqrt(agg1[boot].sum(1)/total)-np.sqrt(agg0[boot].sum(1)/total)
                ci=np.quantile(dif,[.025,.975])
                results.update({prefix+'ci_low':ci[0],prefix+'ci_high':ci[1]})
    return results


def main():
    root=OUT/'runs/clips';summary=[]; controls=[]
    for mf in sorted((root/'native').glob('*/*/meta.json')):
        native=mf.parent; ctx=make_scene(native)
        ids,keys=ctx['ids'],ctx['keys'];flag=np.isin(ids,keys)
        ii=np.where(~flag[:-1]&~flag[1:])[0]
        ic=np.where(flag[:-1]^flag[1:])[0]
        intervals=ctx['refids']; n=ctx['pred']; gt=proper(ctx['gt'][ids])
        assert np.all(intervals[ii]==intervals[ii+1])
        for arm in sorted(root.glob('b*/'+str(native.relative_to(root/'native'))+'/meta.json')):
            meta=json.loads(arm.read_text())
            assert ctx['meta']['raw_ids']==meta['raw_ids'] and ctx['meta']['commit_ids']==meta['commit_ids']
            b=int(meta['policy'][1:]); raw=np.load(arm.parent/'poses.npy')
            assert np.array_equal(raw[flag],ctx['canon'][flag])
            s=aligned(raw,ctx['sim'])
            if not len(ii):continue
            rng=np.random.default_rng(71021+b)
            summary.append(dict(scene=meta['sequence'],split=meta['group'],block=b,pairs=len(ii),
                  intervals=len(np.unique(intervals[ii])),**evaluate(n,s,gt,ii,intervals,rng)))
            if len(ic):
                chk=evaluate(n,s,gt,ic,intervals,rng)
                worst=max(abs(v) for k,v in chk.items() if k.endswith('_difference'))
                assert worst < 2e-8, (meta['sequence'],b,worst)
                controls.append(dict(scene=meta['sequence'],block=b,key_boundary_pairs=len(ic),max_abs_rms_difference=worst))
    if not summary:return
    table(OUTDIR/'per_clip.csv',summary);table(OUTDIR/'negative_control.csv',controls)
    labels=['# 同一 block 跳算决策的相邻帧一致性','','使用已实测的普通帧输出分别重组四种相邻帧组合。N 完整执行，S 跳过目标物理 block。在两帧都为普通帧的每条边，沿用以相同概率取 NN、SS；切换以相同概率取 NS、SN。每帧执行和跳算的概率均为 50%。每个原视频位置的单帧输出分布与计算预算完全一致，差别只在相邻两帧的联合选择。相邻旋转与平移都使用真实 SE(3) 组合，按预热期完整关键帧统一换算尺度。表中 RMS 是先对每条边的两种选择等权求平方误差，再跨边平均后开方。正差表示切换伤害更大。区间只针对单片段内至少 6 个关键帧间隔的配对重采样，每次重抽同一组完整区间。片段与层跨表复用，以下不是 60 个独立视频。该分析使用相同完整记忆，不反映关键帧跳算、绝对位姿、稠密深度或可部署 FPS。','',
    '| block | 确认片段 | 切换提高GT旋转RPE | 切换减沿用中位数 ° | 切换提高GT平移RPE | 切换减沿用中位数 m |','|---:|---:|---:|---:|---:|---:|']
    agg=[]
    for b in sorted({r['block'] for r in summary}):
        sub=[r for r in summary if r['block']==b and r['split']=='confirm']
        if not sub:continue
        ar=[r['gt_rotation_deg_difference'] for r in sub];at=[r['gt_translation_m_difference'] for r in sub]
        labels.append(f'| {b} | {len(sub)} | {sum(v>0 for v in ar)} | {np.median(ar):.4f} | {sum(v>0 for v in at)} | {np.median(at):.5f} |')
        agg.append(dict(block=b,n=len(sub),rotation_worse=sum(v>0 for v in ar),translation_worse=sum(v>0 for v in at),
                median_rotation_increase_deg=np.median(ar),median_translation_increase_m=np.median(at)))
    labels+=['','| 场景 | block | 边数 / 区间数 | GT旋转沿用 ° | GT旋转切换 ° | 差值 ° [95% CI] | GT平移沿用 m | GT平移切换 m |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        ref='gt_rotation_deg_';ci=(' ['+f"{r[ref+'ci_low']:.3f}, {r[ref+'ci_high']:.3f}"+']' if ref+'ci_low' in r else '')
        labels.append(f"| {r['scene']} | {r['block']} | {r['pairs']} / {r['intervals']} | {r[ref+'same']:.3f} | {r[ref+'switch']:.3f} | {r[ref+'difference']:+.3f}{ci} | {r['gt_translation_m_same']:.4f} | {r['gt_translation_m_switch']:.4f} |")
    labels+=['',f'可用块×片段：{len(summary)}。关键帧边界负对照的最大 RMS 差为 {max((r["max_abs_rms_difference"] for r in controls),default=0):.3g}。各自四种组合对真值、对原版的旋转和平移误差均列在 per_clip.csv。']
    table(OUTDIR/'summary.csv',agg)
    (OUTDIR/'report.md').write_text('\n'.join(labels)+'\n')
    print(f'{len(summary)} paired block-clips; {sum(x["pairs"] for x in summary)} ordinary edges counting blocks')


if __name__=='__main__':
    OUTDIR.mkdir(parents=True,exist_ok=True)
    main()
