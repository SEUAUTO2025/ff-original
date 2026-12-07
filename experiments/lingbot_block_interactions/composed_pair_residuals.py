"""Post hoc per-edge replication after subtracting a directional singleton-output null."""
import csv
import itertools
import json
from statistics import mean

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr

from score_interactions import OUT, PREV, Scene, csv_atomic, geo
from select_layouts import CONFIRM, DEVELOP


def indoor_composition(scene, pool, pairs):
    source = OUT / 'runs/single' / scene
    deltas = {}
    for block in pool:
        with np.load(source / f'b{block:02d}.npz') as data:
            if not deltas:
                ctx = Scene(scene, data['ids'])
                old = PREV / scene
                meta = json.loads((old / 'meta.json').read_text())
                idx = np.searchsorted(meta['raw_ids'], ctx.ids)
                pose0 = geo.proper(np.load(old / 'poses.npy')[idx])
                rot0 = Rotation.from_matrix(pose0[:,:3,:3])
            assert np.array_equal(ctx.ids, data['ids'])
            pose = geo.proper(data['poses'])
            deltas[block] = ((rot0.inv()*Rotation.from_matrix(pose[:,:3,:3])).as_rotvec(),
                          pose[:,:3,3]-pose0[:,:3,3], np.log(data['depth'].astype(float)/ctx.native_z),
                          data['intrinsics'].astype(float)-ctx.native_K)
    for a,b in pairs:
        dr,dt,dz,dk = [x+y for x,y in zip(deltas[a], deltas[b])]
        pose = pose0.copy()
        pose[:,:3,:3] = (rot0*Rotation.from_rotvec(dr)).as_matrix()
        pose[:,:3,3] += dt
        depth = ctx.native_z*np.exp(dz)
        intrinsics = ctx.native_K+dk
        assert np.isfinite(depth).all() and (depth>0).all() and (np.linalg.det(intrinsics)>0).all()
        yield (a,b), ctx.score(pose,depth,intrinsics)


def main():
    pool = json.loads((OUT/'pair_selection.json').read_text())['pool']
    pairs = list(itertools.combinations(sorted(pool),2))
    with (OUT/'per_clip.csv').open() as f:
        cells = {(r['scene'],tuple(json.loads(r['blocks']))):r for r in csv.DictReader(f)
                 if r['group'] in ('pair','single','native')}
    with (OUT/'pose_addition.csv').open() as f:
        poses = {(r['scene'], r['arm'], r['metric']):r for r in csv.DictReader(f) if r['family']=='low_risk_pairs'}
    clips = []
    for split,scenes in (('dev',DEVELOP),('confirm',CONFIRM)):
        for scene in scenes:
            dense = dict(indoor_composition(scene,pool,pairs)) if scene.startswith('7scenes/') else {}
            for a,b in pairs:
                actual = cells[scene,(a,b)]
                base = cells[scene,()]
                metrics = ('gt_key_rot_deg','gt_key_trans_m') + (('covis_cm','gt_depth_absrel_pct') if dense else ())
                for metric in metrics:
                    real = float(actual[metric])
                    scalar = sum(float(cells[scene,(i,)][metric]) for i in (a,b))-float(base[metric])
                    if (scene,actual['arm'],metric) in poses:
                        pose = poses[scene,actual['arm'],metric]
                        assert abs(float(pose['real_loss'])-real)<1e-7
                        assert abs(float(pose['scalar_loss'])-scalar)<1e-7
                        predicted = float(pose['vector_loss'])
                    else:
                        predicted = float(np.mean(dense[a,b][metric]))
                    clips.append(dict(scene=scene,split=split,a=a,b=b,metric=metric,actual=real,
                                      scalar_prediction=scalar,composed_prediction=predicted,
                                      scalar_residual=real-scalar,composed_residual=real-predicted))
    csv_atomic(OUT/'composed_residual_per_clip.csv',clips)
    edges = []
    for metric in ('gt_key_rot_deg','gt_key_trans_m','covis_cm','gt_depth_absrel_pct'):
        for a,b in pairs:
            row = dict(metric=metric,a=a,b=b)
            for split,expected in (('dev',4),('confirm',6)):
                chosen = [r for r in clips if r['split']==split and r['metric']==metric and (r['a'],r['b'])==(a,b)]
                assert len(chosen)==(expected//2 if metric in ('covis_cm','gt_depth_absrel_pct') else expected)
                for k in ('scalar','composed'):
                    row[split+'_'+k] = mean(r[k+'_residual'] for r in chosen)
            edges.append(row)
    csv_atomic(OUT/'composed_residual_per_edge.csv',edges)
    stats = {}
    for metric in ('gt_key_rot_deg','gt_key_trans_m','covis_cm','gt_depth_absrel_pct'):
        selected = [r for r in edges if r['metric']==metric]
        assert len(selected)==45
        stats[metric] = {}
        for k in ('scalar','composed'):
            dev,confirm = [np.array([r[split+'_'+k] for r in selected]) for split in ('dev','confirm')]
            nums = dict(rho=float(spearmanr(dev,confirm).statistic),same_sign=int(((dev*confirm)>0).sum()),
                        dev_positive=int((dev>0).sum()),confirm_positive=int((confirm>0).sum()),
                        confirm_mean_abs=float(np.mean(abs(confirm))))
            # Separate effects consistently associated with one node from effects of the particular pair.
            # The other 44 measured edges fit the two incident node propensities in each split.
            membership = np.asarray([[e in (row['a'],row['b']) for e in pool] for row in selected],dtype=float)
            debiased = []
            for observed in (dev,confirm):
                heldout = []
                for i in range(len(selected)):
                    keep = np.arange(len(selected))!=i
                    props = np.linalg.lstsq(membership[keep],observed[keep],rcond=None)[0]
                    heldout.append(observed[i]-membership[i]@props)
                debiased.append(heldout)
            nums['leave_edge_out_node_adjusted_rho']=float(spearmanr(*debiased).statistic)
            stats[metric][k]=nums
    (OUT/'composed_residual_summary.json').write_text(json.dumps(stats,indent=2)+'\n')
    text=['# 扣除单删几何方向后，双删残差跨场景能否复现','',
          '事后机制检查，结果不参与布局选择。10个候选块构成45对，各对在4个开发与6个确认片段中分别计算真实双删误差减去预测误差。先在同一片段的24个普通帧上求有符号均值，再按片段等权在各分组中求均值。仅室内有注册深度及共视表面，分别为2个开发、3个确认片段。两组对应边的Spearman衡量不同边的残差排序是否重现。正负相同数衡量哪一侧的预测偏差得以复现。','',
          '标量预测为两个单删真值误差之和减原版误差。几何合成预测根据两个单删相对同一原版的旋转切向量、平移向量、深度对数变化和内参变化求和，再以同一个原生关键帧和真值掩码重算误差。','',
          '| 真值指标 | 标量排名 | 合成排名 | 标量同号 | 合成同号 | 确认平均绝对残差，标量 | 确认平均绝对残差，合成 |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for metric,parts in stats.items():
        a,b=parts['scalar'],parts['composed']
        text.append(f"| {metric} | {a['rho']:.3f} | {b['rho']:.3f} | {a['same_sign']}/45 | {b['same_sign']}/45 | {a['confirm_mean_abs']:.5f} | {b['confirm_mean_abs']:.5f} |")
    text+=['','表中最后两列将各边确认片段平均残差取绝对值，再对45条边求均值。45对共享10个单块，所有候选也共享各段输入帧，不能视为45个独立实验。','',
           '进一步检查重复出现某个单块的影响。对每条边，在开发和确认组内分别用另外44条边拟合「块 i 的倾向 + 块 j 的倾向」，各用自身拟合值扣除留出边的单块倾向，再比较45条边剩余量的跨组排名。该检查也属事后描述，不提供独立样本显著性。','',
           '| 真值指标 | 标量，控制单块倾向后 | 方向合成，控制单块倾向后 |','|---|---:|---:|']
    for metric,parts in stats.items():
        text.append(f"| {metric} | {parts['scalar']['leave_edge_out_node_adjusted_rho']:.3f} | {parts['composed']['leave_edge_out_node_adjusted_rho']:.3f} |")
    (OUT/'composed_residuals.md').write_text('\n'.join(text)+'\n')


if __name__=='__main__': main()
