"""Short report comparing native stream, strong cheap controls, and four one-step learned components."""
import json,numpy as np,pandas as pd
from pathlib import Path
base=Path(__file__).resolve().parents[2]/'outputs/write_value_round1/future'
def main():
    audit=json.loads((base/'response_audit.json').read_text()); raw=pd.read_csv(base/'stream_metrics.csv')
    data=raw[raw.folder.str.startswith('fresh/')]
    txt=['# 校准历史时，直接拟合之后的注意力读出','',
         '6 段视频共 '+str(sum(r['events'] for r in json.loads((base/'fit.json').read_text())))+' 次真实匹配干预用于校准。固定原图和网络参数，用当前图像浅层特征、最近真实写入及几何投影，预测本次空间 V 的修正量。当前帧在写入阶段看不到任何未来图像。每次候选所用参数量及在线计算相同，比较拟合真实缓存 V、拟合未来查询所需的读出修正、混合目标，以及按该次写入实际占到的注意力质量加权。所有方法的 Key 使用同样的几何投影。','',
         '## 固定其他缓存页，测真实后续查询','',
         '两段独立视频各18次写入。使用写入后第1与第4张图像在同一冻结历史上做探针。误差以只做几何搬运作为1。注意力分母比值极端时训练目标做了截断，数据中的比例见原始审计。','',
         '| 留出视频 | 目标 | 原始 V 相对 MSE | 按分区权重还原的注意力输出相对 MSE |','|---|---|---:|---:|']
    for a in audit:
        for k,v in a['relative_to_transport'].items():
            txt.append(f"| {a['seq']} | {k} | {v['token_mse']:.3f} | {v['weighted_read_mse']:.3f} |")
    txt+=['','## 在线连续运行，独立留出各256帧','','| 序列 | 写入方法 | FPS | Sim(3) ATE (m) | 固定坐标 ATE (m) | Kinect F1@5cm (%) |','|---|---|---:|---:|---:|---:|']
    for (s,p),v in data.groupby(['seq','policy']):
        r=v.iloc[0];fps=np.exp(np.log(v.FPS).mean());f1='—' if pd.isna(r.F1_at5cm) else f'{r.F1_at5cm:.2f}'
        txt.append(f'| {s} | {p} | {fps:.2f} | {r.ATE:.4f} | {r.ATE_common:.4f} | {f1} |')
    txt+=['','在额外的整个校准视频留一验证中，也没有发现按注意力输出校准在浅、中或深层能稳定胜过几何搬运。对相同计算预算的真实轨迹，简单的省写也一直是必要的对照。这里只排除当前输入与线性修正组合，不能从本实验推出未来读出目标本身无效。','','[独立查询审计](response_audit.json) · [按层留一验证](heldout_layers.csv) · [全部实时数据](stream_metrics.csv) · [线上实验配置](plan.json)']
    (base/'report.md').write_text('\n'.join(txt)+'\n')
if __name__=='__main__':main()
