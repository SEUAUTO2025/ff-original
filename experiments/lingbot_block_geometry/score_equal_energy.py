"""Summarize b02 minus b01 on matched ordinary frames, with actual applied perturbation energy."""
import csv
from pathlib import Path
import sys

import numpy as np
from score_geometry import table

MEASURES = ('gt_key_rot_delta_deg','gt_key_trans_delta_m','gt_position_delta_m',
            'gt_depth_absrel_delta_pp','covis_delta_cm','rotation_shift_deg',
            'position_shift_m','depth_shift_pct','covis_displacement_cm')


def main(out):
    scores=out/'per_frame.csv'
    if not scores.exists():
        return
    grouped={}
    for r in csv.DictReader(scores.open()):
        if r['policy'] in ('b01','b02') and int(r['is_key'])==0:
            grouped.setdefault(r['scene'],{}).setdefault(r['policy'],{})[int(r['raw_id'])]=r
    result=[]; energy=[]; covis_intervals=[]
    for scene,two in grouped.items():
        if two.keys()!={'b01','b02'}:
            continue
        a,b=two['b01'],two['b02']
        ids=sorted(a)
        assert ids==sorted(b)
        en=[dict(np.load(out/'runs/clips'/arm/scene/'energy.npz')) for arm in ('b01','b02')]
        for record in en:
            np.testing.assert_array_equal(record['ids'],ids)
            assert (record['special_max_abs']==0).all()
            assert np.min(record['target_rms'])>0 and (record['actual_rms']>0).all()
            np.testing.assert_allclose(record['target_rms'],np.minimum(record['common_rms'],record['spatial_rms']),rtol=1e-6)
        np.testing.assert_allclose(en[0]['target_rms'],en[1]['target_rms'],rtol=1e-6)
        x,y=en[0]['actual_rms'],en[1]['actual_rms']
        rt=y/x
        target=en[0]['target_rms']
        row={'scene':scene,'ordinary':len(ids),'key_intervals':len({a[i]['reference_id'] for i in ids}),
             'target_pct_full_rms_median':100*float(np.median(target/en[0]['full_update_rms'])),
             'actual_rms_b02_div_b01_median':float(np.median(rt)),
             'actual_rms_b02_div_b01_min':float(np.min(rt)),'actual_rms_b02_div_b01_max':float(np.max(rt)),
             'actual_rms_differ_within_1pct_fraction':float(np.mean(np.abs(rt-1)<.01)),
             'max_arm_abs_actual_minus_target_pct':100*max(np.max(abs(x/target-1)),np.max(abs(y/target-1))),
             'special_max_abs_both':0.}
        for f in MEASURES:
            if a[ids[0]].get(f,'')=='':
                continue
            av=np.array([float(a[i][f]) for i in ids]);bv=np.array([float(b[i][f]) for i in ids])
            diff=bv-av
            row[f+'_b01_median']=np.median(av)
            row[f+'_b02_median']=np.median(bv)
            row[f+'_paired_b02_minus_b01_median']=np.median(diff)
            row[f+'_paired_b02_larger_fraction']=np.mean(diff>0)
        if 'covis_delta_cm_paired_b02_minus_b01_median' in row:
            paired=np.array([float(b[i]['covis_delta_cm'])-float(a[i]['covis_delta_cm']) for i in ids])
            interval=np.array([int(a[i]['reference_id']) for i in ids])
            chunks=np.array_split(paired,np.flatnonzero(np.diff(interval))+1)
            rng=np.random.default_rng(543)
            samples=rng.integers(len(chunks),size=(4000,len(chunks)))
            medians=[np.median(np.concatenate([chunks[j] for j in seq])) for seq in samples]
            lb,ub=np.quantile(medians,[.025,.975])
            covis_intervals.append(dict(scene=scene,key_intervals=len(chunks),spatial_lower_intervals=sum(np.median(c)<0 for c in chunks),
                                        median_cm=np.median(paired),ci_low_cm=lb,ci_high_cm=ub))
        result.append(row)
        for j,i in enumerate(ids):
            energy.append(dict(scene=scene,raw_id=i,common_rms_actual=x[j],spatial_rms_actual=y[j],
                               ratio_spatial_over_common=rt[j],target_rms=target[j],
                               target_fraction_full=target[j]/en[0]['full_update_rms'][j],
                               special_max_abs=0))
    if not result:return
    table(out/'paired_equal_energy.csv',result)
    table(out/'energy_check.csv',energy)
    if covis_intervals:
        table(out/'covis_paired_intervals.csv',covis_intervals)
    def val(r,f):
        return '—' if f not in r else f"{float(r[f]):+.4f}"
    lines=['# 第24个物理 block 的两种等能量干预','',
           '在同一个普通帧的完整 global block 输出上分别减去空间常量更新或逐 patch 去均值更新，只有图像 patch 发生干预。两臂对每帧使用相同目标 RMS。下表在帧内配对后取每段中位数，差值为去空间差异更新（b02）减去空间常量更新（b01）。相邻视频帧相互相关，按场景列出。固定锚标定与遮挡筛选沿用主实验。','',
           '| 片段 | 普通帧 / 关键间隔 | b02/b01 实际 RMS 范围 | GT关键帧相对转角误差差 ° | GT深度AbsRel差 pp | 共视分歧差 cm | 相对原版旋转偏移差 ° | 相对原版深度偏移差 % |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in result:
        vals=[val(r,f+'_paired_b02_minus_b01_median') for f in
              ('gt_key_rot_delta_deg','gt_depth_absrel_delta_pp','covis_delta_cm','rotation_shift_deg','depth_shift_pct')]
        lines.append(f"| {r['scene']} | {r['ordinary']} / {r['key_intervals']} | "
                     f"{r['actual_rms_b02_div_b01_min']:.5f}–{r['actual_rms_b02_div_b01_max']:.5f} | "
                     +' | '.join(vals)+' |')
    if covis_intervals:
        lines.extend(['','## 室内共视分歧的区间内复核','',
                      '按最近提交帧分组，在同一房间内对关键帧区间配对重采样 4000 次。区间仅描述该片段内的变化，连续区间共享历史，不能作为跨房间泛化推断。','',
                      '| 房间 | 去空间差异后分歧更小的关键帧区间 | b02−b01 中位数及组内重采样区间（cm） |',
                      '|---|---:|---:|'])
        for r in covis_intervals:
            lines.append(f"| {r['scene']} | {r['spatial_lower_intervals']}/{r['key_intervals']} | {r['median_cm']:+.3f} [{r['ci_low_cm']:+.3f}, {r['ci_high_cm']:+.3f}] |")
    (out/'energy_geometry.md').write_text('\n'.join(lines)+'\n')
    print(f'{len(result)} paired energy scenes',flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
