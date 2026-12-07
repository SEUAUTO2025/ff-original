from pathlib import Path
import csv
import json
import numpy as np
D=Path(__file__).resolve().parents[2]/'outputs/write_value_round1/lifetime'
FIELDS=['loss','depth_pct','rot_deg','trans_pct','ate_m','age_mean','max_age']

def main():
    R=list(csv.DictReader((D/'table.csv').open()))
    keys=sorted({(r['seq'],r['start']) for r in R});assert len(R)==60 and len(keys)==6
    blocks={(s,t):{r['mode']:r for r in R if r['seq']==s and r['start']==t} for s,t in keys}
    modes=list(next(iter(blocks.values())))
    for rows in blocks.values():
        for k,v in rows.items():
            if k!='native':assert int(v['precise_patch_total'])==1152
        rows['random_mean']={field:np.mean([float(rows[k][field]) for k in ['random0','random1']]) for field in FIELDS}
    modes=['position','random_mean','round_robin','screen_age','material_age','material_age_pos','burst','future']
    summary=[];comparison=[]
    for mode in modes:
        def metric(k,relative):
            f=[float(rows[mode][k])/(max(1e-10,float(rows['random_mean'][k])) if relative else 1.) for rows in blocks.values()]
            return float(np.mean(f))
        def ratio(k,ref):
            return [float(r[mode][k])/max(float(r[ref][k]),1e-10) for r in blocks.values()]
        for reference in ['screen_age','round_robin','position','burst','random_mean']:
            result=dict(policy=mode,reference=reference)
            for k in FIELDS[:5]:
                x=ratio(k,reference)
                result[k+'_ratio']=float(np.mean(x));result[k+'_wins']=sum(i<1 for i in x)
            comparison.append(result)
        summary.append(dict(mode=mode,ratio_joint_to_random=metric('loss',True),ratio_depth_to_random=metric('depth_pct',True),ratio_ate_to_random=metric('ate_m',True),mean_material_age=metric('age_mean',False),mean_max_age=metric('max_age',False)))
    for file,rows in [('paired.csv',comparison),('summary.csv',summary)]:
        with (D/file).open('w') as fp:
            wr=csv.DictWriter(fp,rows[0]);wr.writeheader();wr.writerows(rows)
    lines=['# 连续写入时，按历史材料的寿命分配计算','','KITTI 00、7Scenes RedKitchen、VBR Campus0 各两个留出片段。在 8 次连续写入间，空间 K/V 总是使用同样的 1152 个精确 patch。写入时刻与原版相同，未修补位置的空间 K/V 全部用同一光流与 RoPE 校正搬运。排程不会访问未来帧和真实位姿。相机与特殊 token 随实际网络正常运行。测量每次写入处及其下一帧，再读出末次写入后第 2、3 帧。原版 GT 对齐在同窗口中使用同一 Sim(3)。这里给出写入质量诊断，实际在线速度须由相应真实前向实现测量。','','| 方法 | 综合误差 / 随机 | 深度误差 / 随机 | ATE / 随机 | 材料平均年龄 | 最老材料年龄的窗口均值 |','|---|---:|---:|---:|---:|---:|']
    for r in summary:
        lines.append('| {mode} | {ratio_joint_to_random:.3f} | {ratio_depth_to_random:.3f} | {ratio_ate_to_random:.3f} | {mean_material_age:.3f} | {mean_max_age:.2f} |'.format(**r))
    lines+=['','每项比值先在相同片段对两个独立随机策略平均值归一化，再对 6 个片段等权平均。age 为自上一次按原模型精确写入以来经过的写入次数，沿光流继承。screen_age 按屏幕位置累计年龄，material_age 按光流踪迹继承年龄，平局策略相同。burst 在第 4、8 次写入使用全部精确空间 patch，其他 6 次全部搬运，精确 patch 总数相同。','','| 序列 / 起点 | 原版 ATE (m) | 固定位置 | 屏幕年龄 | 跨帧材料年龄 | 平衡轮换 | 周期整页刷新 |','|---|---:|---:|---:|---:|---:|---:|']
    for (s,t),rows in blocks.items():
        lines.append('| '+s+' / '+t+' | '+' | '.join([f"{float(rows[k]['ate_m']):.4f}" for k in ['native','position','screen_age','material_age','round_robin','burst']])+' |')
    lines+=['','每个策略的单窗口结果在 table.csv。paired.csv 给各个同预算对照的逐窗口平均比值与胜场。原版偏差是相对 native 的诊断；ATE 来自各片段 GT。']
    (D/'report.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
