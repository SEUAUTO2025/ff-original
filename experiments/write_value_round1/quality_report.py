"""Summarize independent events and sequence-level repeated-write outcomes."""
from pathlib import Path
import json,csv
import numpy as np
OUT=Path(__file__).resolve().parents[2]/'outputs/write_value_round1/quality'
POL=['uniform','flow_error','position','future','single_tile_oracle']
def metric_component(p,idx):
    if idx=='loss':return p['loss']
    return np.array(p['diff'])[:,idx].mean()
def ratios():
    files=list((OUT/'unseen').glob('*/*.json'))
    events=[json.loads(p.read_text()) for p in files]
    rows=[]
    for mode in POL:
        for seq in sorted(set(x['seq'] for x in events)) + ['all']:
            E=[e for e in events if seq=='all' or e['seq']==seq]
            record=dict(seq=seq,policy=mode,events=len(E))
            for label,idx in [('future_joint','loss'),('depth',0),('rotation',1),('translation',2)]:
                values=[]
                for e in E:
                    random=np.mean([metric_component(e['policies']['random'+str(i)],idx) for i in range(3)])
                    values.append(metric_component(e['policies'][mode],idx)/max(1e-10,random))
                record[label]=round(float(np.mean(values)),4)
                if idx=='loss':record['events_better']=sum(v<1 for v in values)
            rows.append(record)
    return rows
def write():
    rows=ratios()
    if not rows:return
    f=OUT/'unseen_paired.csv'
    with f.open('w') as fh:
        w=csv.DictWriter(fh,rows[0]);w.writeheader();w.writerows(rows)
    R=list(csv.DictReader((OUT/'rollouts.csv').open()))
    text=['# 历史写入的局部修补实验','','原始写入时刻、当前完整计算、特殊 token、相机状态均固定。一次写入含 576 个空间 patch，按 2×4 个等面积区域分组，8 选 2 做精确写入，其余 432 个 patch 的 24 层 K/V 用前次写入按光流搬运并转换 RoPE。训练与推理特征只用已有参考图像及当前 RGB。当前完整计算提供用于干预的精确 patch；本实验不测净加速。','','## 单次写入对未来只读查询的影响','','每个验证序列选 4 个写入事件。+1、+4、+8 三个实际未来 RGB 查询独立读取同一干预后的缓存；各查询不推进时间。综合损失 = 深度相对误差(%) + 4×旋转误差(°) + 除以原版中位深度的平移误差(%)。原版输出为基准。下表在每一事件内除以三次等预算随机修补的均值，再等权平均，越低越好。','','| 方法 | KITTI 08 | Office | Colosseo | 12 事件平均 | 优于随机的事件数 |','|---|---:|---:|---:|---:|---:|']
    for pol in POL:
        x={r['seq']:r for r in rows if r['policy']==pol}
        text.append('| '+pol+' | '+' | '.join(f"{x[key]['future_joint']:.3f}" for key in ['kitti/08','7scenes/office','vbr/colosseo_train0_processed_aligned','all'])+f" | {x['all']['events_better']}/12 |")
    text+=['','position 使用开发集学到的一张固定空间排序图。future 使用相同训练标签，根据当前画面的运动、光度差和位置预测各区域的未来效用。single_tile_oracle 使用这次测试事件未来查询的答案，依据单区域修补收益排次，作为可达到的参照，不可在线部署。','','## 连续五次写入后的帧级输出','','各序列从同一原始历史开始，连续改五次写入，逐帧读取并计算到最后一次干预后的第 3 帧。深度栏比较原版当前帧，ATE 使用未改写原版在该片段对 GT 拟合的同一 Sim(3)。每个场景只有一个片段。','','| 序列 | 方案 | 帧数 | 深度偏差 (%) | 旋转偏差 (°) | GT ATE (m) |','|---|---|---:|---:|---:|---:|']
    for seq in sorted(set(r['seq'] for r in R)):
        rr=[r for r in R if r['seq']==seq]
        for pol in ['native','random mean','flow_error','position','future']:
            choice=[r for r in rr if (r['policy'].startswith('random') if pol=='random mean' else r['policy']==pol)]
            if not choice:continue
            avg=lambda k:np.mean([float(r[k]) for r in choice])
            text.append(f"| {seq} | {pol} | {choice[0]['n']} | {avg('depth_pct_future'):.3f} | {avg('rotation_degrees_future'):.3f} | {avg('ate_common_m'):.4f} |")
    text+=['','原始每事件结果在 discovery、unseen 子目录，连续干预逐帧结果保存在 rollout。']
    (OUT/'report.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':write()
