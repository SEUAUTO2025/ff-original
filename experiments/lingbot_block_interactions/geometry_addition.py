"""Fixed-history pose null: sum singleton perturbations as vectors before taking GT error norms."""
from pathlib import Path
import json

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr

from score_interactions import OUT, PREV, csv_atomic, geo, Scene


def numeric(w):
    return float(np.mean(w))


def main():
    res=[]
    all_arm={}
    for path in sorted((OUT/'runs').glob('*/*/*/*.npz')):
        group,ds,scene,stem=path.relative_to(OUT/'runs').parts
        if group not in ('single','pair','multi') or '.tmp.' in stem:
            continue
        with np.load(path) as a:
            all_arm.setdefault(ds+'/'+scene,{})[tuple(a['blocks'])]=(group,path.stem,np.array(a['ids']),np.array(a['poses']))
    pool_file=OUT/'pair_selection.json'
    pool=set(json.loads(pool_file.read_text())['pool']) if pool_file.exists() else set()
    for scene,arms in all_arm.items():
        combos=[bs for bs in arms if len(bs)>1 and all((b,) in arms for b in bs)]
        if not combos:
            continue
        ctx=Scene(scene,arms[combos[0]][2])
        native=ctx.native_poses
        r0=Rotation.from_matrix(native[:,:3,:3]); x0=native[:,:3,3]
        def absolute_loss(mats):
            r,t=geo.rel_error(ctx.recent,mats,ctx.gt_ref,ctx.gt)
            return r,t
        baseline=absolute_loss(native)
        topo={}
        for blocks,(_group,arm,ids,poses) in arms.items():
            assert np.array_equal(ids,ctx.ids)
            moved=geo.aligned(poses,ctx.sim)
            topo[blocks]=((r0.inv()*Rotation.from_matrix(moved[:,:3,:3])).as_rotvec(),moved[:,:3,3]-x0,absolute_loss(moved),moved)
        for blocks in combos:
            group,arm,_,_=arms[blocks]
            single=[topo[(b,)] for b in blocks]
            rr=np.sum([st[0] for st in single],axis=0)
            tt=np.sum([st[1] for st in single],axis=0)
            approx=native.copy()
            approx[:,:3,:3]=(r0*Rotation.from_rotvec(rr)).as_matrix()
            approx[:,:3,3]+=tt
            vec=absolute_loss(approx)
            *_,actual,moved=topo[blocks]
            for index,metric in enumerate(('gt_key_rot_deg','gt_key_trans_m')):
                scalar=baseline[index]+sum((st[2][index]-baseline[index]) for st in single)
                real=actual[index]
                floored=np.maximum(0.,scalar)
                if index==0:
                    net_err=np.degrees((Rotation.from_matrix(approx[:,:3,:3]).inv()*Rotation.from_matrix(moved[:,:3,:3])).magnitude())
                else:
                    net_err=np.linalg.norm(approx[:,:3,3]-moved[:,:3,3],axis=1)
                family='low_risk_pairs' if group=='pair' and set(blocks)<=pool else ('structural_pairs' if group=='pair' else group)
                res.append(dict(scene=scene,split=ctx.split,group=group,family=family,arm=arm,n=len(ctx.ids),metric=metric,
                    native_loss=numeric(baseline[index]),real_loss=numeric(real),scalar_loss=numeric(scalar),
                    vector_loss=numeric(vec[index]),floored_scalar_loss=numeric(floored),
                    mean_abs_frame_error_scalar=numeric(abs(real-scalar)),
                    mean_abs_frame_error_floored_scalar=numeric(abs(real-floored)),
                    mean_abs_frame_error_vector=numeric(abs(real-vec[index])),
                    mean_abs_clip_error_scalar=abs(numeric(real)-numeric(scalar)),
                    mean_abs_clip_error_vector=abs(numeric(real)-numeric(vec[index])),
                    observed_minus_scalar=numeric(real-scalar),observed_minus_vector=numeric(real-vec[index]),
                    actual_to_composed_pose_error=numeric(net_err)))
    csv_atomic(OUT/'pose_addition.csv',res)
    summary=[]
    for scene,group,metric in sorted({(r['scene'],r['family'],r['metric']) for r in res}):
        test=[r for r in res if (r['scene'],r['family'],r['metric'])==(scene,group,metric)]
        if len(test)<2: continue
        y=np.array([r['real_loss'] for r in test])
        row=dict(scene=scene,split=test[0]['split'],group=group,metric=metric,n_arms=len(y))
        for k in ('scalar','floored_scalar','vector'):
            p=np.array([r[k+'_loss'] for r in test])
            row[k+'_mae_between_clip_means']=numeric(abs(y-p))
            row[k+'_mean_frame_mae']=numeric([r['mean_abs_frame_error_'+k] for r in test])
            row[k+'_rank_corr']=float(spearmanr(y,p).statistic) if np.std(y)>0 and np.std(p)>0 else None
        summary.append(row)
    csv_atomic(OUT/'pose_addition_summary.csv',summary)
    if not res: return
    lines=['# 单删的几何扰动合成对照','','每帧将两个单删引起的旋转变化相对原版取 SO(3) 对数，以相同原版朝向为坐标基，把切空间三维向量相加后再取指数。平移扰动在同一原生锚点的米制坐标内相加。以合成的当前帧位姿重新计算相对同一关键帧的真值误差。该对照在候选单删以外无需双删输出，非可部署推理策略。','',
        '标量预测直接相加两次单删的真值误差增量。由于范数是非线性的，只有在几何向量合成也预测差时，才有理由认为单删后果不能在输出空间近似叠加。姿态偏离该局部模型仍不能独立证明两层执行了相同的几何推理。结果按片段和候选集列出，表内是不同组合的逐帧绝对预测误差的平均及片段均值排名相关。','',
        '| 分组 | 片段 | 组合数 | GT指标 | 标量MAE | 向量MAE | 标量排名 | 向量排名 |','|---|---|---:|---|---:|---:|---:|---:|']
    for r in summary:
        def f(k):
            return '—' if r.get(k) is None else f"{r[k]:.3f}"
        lines.append('| '+' | '.join([r['group'],r['scene'],str(r['n_arms']),r['metric'],f('scalar_mean_frame_mae'),f('vector_mean_frame_mae'),f('scalar_rank_corr'),f('vector_rank_corr')])+' |')
    lines+=['','### 低风险池内45个双删的完整片段','','每个片段先独立计算候选排名和逐帧预测绝对误差。下表给出片段中位数。将每帧标量相加预测截到非负作为补充对照，用于检查负误差预测能解释多少差距。','',
            '| 分组 | 真值指标 | 完整片段 | 标量排名 | 截零标量排名 | 向量排名 | 向量排名高于标量的片段 | 标量 MAE | 截零标量 MAE | 向量 MAE |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for split in ('dev','confirm'):
        for metric in ('gt_key_rot_deg','gt_key_trans_m'):
            rows=[r for r in summary if r['split']==split and r['metric']==metric and r['group']=='low_risk_pairs' and r['n_arms']==45]
            if not rows:continue
            def median_field(field):return float(np.median([r[field] for r in rows]))
            ranks=[f"{median_field(k+'_rank_corr'):.3f}" for k in ('scalar','floored_scalar','vector')]
            maes=[f"{median_field(k+'_mean_frame_mae'):.5f}" for k in ('scalar','floored_scalar','vector')]
            wins=sum(r['vector_rank_corr']>r['scalar_rank_corr'] for r in rows)
            lines.append('| '+' | '.join([split,metric,str(len(rows)),*ranks,f'{wins}/{len(rows)}',*maes])+' |')
    (OUT/'pose_addition.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__': main()
