"""Summarize declared transaction experiments and distinguish delayed commit from simple retiming."""
import json,csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/write_value_round1/transaction'
ORDER=['age4','native_matched','skip','clock','project','rollback_native','eligible_previous','recent','recent_project','early']
def render():
    rows=[];audits=[]
    for dest in sorted(OUT.glob('*')):
        if not dest.is_dir() or not (dest/'age4.json').exists():continue
        ref=json.loads((dest/'age4.json').read_text())
        for mode in ORDER:
            f=dest/(mode+'.json')
            if not f.exists():continue
            v=json.loads(f.read_text())
            rows.append(dict(seq=v['seq'],frames=v['frames'],policy=mode,fps=v['fps'],ratio_fps=v['fps']/ref['fps'],
               ate_m=v['ate_local_sim3_m'],ate_common_m=v['ate_common_m'],rpe_trans_m=v['rpe_translation_m'],
               rpe_rot_deg=v['rpe_rotation_deg'],depth_pct=v['depth_delta_pct'],matched_target=v['counts'].get('cheap',0)+v['counts'].get('early_target_matched',0),
               sources=v.get('staged_success'),missing_donors=v['counts'].get('missing_donor_native'),tokens=v.get('real_neural_forwards')))
        for l,r,tag in [('recent','early','late_vs_early'),('rollback_native','native_matched','no_mutation'),
                        ('recent','age4','no_opportunity'),('recent_project','recent','geom_vs_direct')]:
            if not all((dest/(k+'.npz')).exists() for k in (l,r)):continue
            with np.load(dest/(l+'.npz')) as a,np.load(dest/(r+'.npz')) as b:
                poses=(a['poses']==b['poses']).reshape(len(a['poses']),-1).all(1)
                deps=(a['depth']==b['depth']).reshape(len(a['depth']),-1).all(1)
                ordinal=np.flatnonzero(~poses|~deps)
                max_delta=np.abs(a['poses']-b['poses']).max()
            rows_l=json.loads((dest/(l+'.json')).read_text());rows_r=json.loads((dest/(r+'.json')).read_text())
            paired={e['target']:e['source'] for e in rows_l.get('events',[])}
            er={e['target']:e['source'] for e in rows_r.get('events',[])}
            events_same=sum(er.get(t)==x for t,x in paired.items())
            audits.append(dict(seq=ref['seq'],pair=tag,left=l,right=r,n=ref['frames'],identical_poses=int(poses.sum()),identical_depth=int(deps.sum()),
                               max_abs_pose=float(max_delta),first_divergence=int(ordinal[0]) if len(ordinal) else None,
                               same_donors=events_same,union_targets=len(set(paired)|set(er))))
    if not rows:return
    for name,R in [('metrics.csv',rows),('audit.csv',audits)]:
        if R:
            with (OUT/name).open('w') as fp:
                wr=csv.DictWriter(fp,R[0]);wr.writeheader();wr.writerows(R)
    lines=['# 原始临时 K/V 延迟提交','','在每隔一次计划写入前的四帧内，找最近一次已经付费的只读完整前向。该前向在与目标相同的逻辑编号下已生成 24 层 K/V、五个特殊 token 和相机头状态。正常情况下这些内容会被丢弃。主方案一直保留在不可见的空闲页，目标匹配成功时发布，下一次真正神经前向会使陈旧暂存失效。所有帧照常输出位姿与深度；年龄/调度用原序列的计划写入位置，所有 FPS 含模型、跟踪、暂存及发布时间，公共输入已经上传。单遍同步热身后计时。','','| 场景 | 方案 | FPS | 相对 Age4 | ATE (m) | 固定对齐 ATE (m) | 旋转 RPE (°) | 相对 Age4 深度偏差 % | 成功暂存/提前提交 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append('| {seq} | {policy} | {fps:.2f} | {ratio_fps:.3f}× | {ate_m:.4f} | {ate_common_m:.4f} | {rpe_rot_deg:.3f} | {depth_pct:.2f} | '.format(**r)+('—' if r['sources'] is None else str(r['sources']))+' |')
    if audits:
        lines+=['','| 场景 | 核验 | 位姿完全相同帧数 | 深度完全相同帧数 | 首个差异帧 |','|---|---|---:|---:|---:|']
        for a in audits:
            lines.append('| {seq} | {pair} | {identical_poses}/{n} | {identical_depth}/{n} | '.format(**a)+str(a['first_divergence'])+' |')
    lines+=['','recent 为不拷贝空间页的原样延迟发布；recent_project 用匹配位姿与深度将该临时页重投影到目标视角；early 在来源帧就立即提交；eligible_previous 在同样有暂存机会时改用更早的持久写入作来源；rollback_native 记录临时相机状态后丢弃，对照 native_matched 原有写入路径。已有写入对照 project 总是用最近一次真实历史写入做重投影；skip 忽略计划写入，clock 只推进时钟。ATE 的两个栏分别为每条轨迹自行 Sim(3) 对齐、共同 Age4 参考对齐。深度偏差是相对于 Age4 的稀疏输出差，不是真值深度。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':render()
