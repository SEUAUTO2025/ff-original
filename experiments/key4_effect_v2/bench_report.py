from pathlib import Path
import json,csv
out=Path('outputs/key4_effect_v2/live')
rows=[];summary=[]
for f in sorted(out.glob('*.json')):
 if f.name.endswith('.partial.json'):continue
 d=json.loads(f.read_text());ss=d['summary']
 if 'fast' not in ss:continue
 for pol,s in ss.items():
  rows.append(dict(scene=d['scene'],dataset=d['dataset'],start=d['start'],length=d['length'],policy=pol,**s))
 summary.append('| '+d['scene']+' | '+' | '.join(f"{ss[pol]['fps']:.2f}" for pol in ('fixed','imitation','fast'))+f" | {ss['fast']['fps']/ss['fixed']['fps']:.3f}× | {ss['fast']['fps']/ss['imitation']['fps']:.3f}× | {ss['fast']['p95_ms']:.2f} |")
if rows:
 with (out/'metrics.csv').open('w') as fp:
  w=csv.DictWriter(fp,rows[0]);w.writeheader();w.writerows(rows)
(out/'report.md').write_text('\n'.join(['# 冻结开关的快速输入：单卡 ABCCBA 实测','','原图已解码、完整模型输入已预置GPU，未提前计算或缓存策略缩略图。三组以相同帧顺序逐帧运行，前缀保持原序列 Uniform320，3次预热后交错 A–B–C–C–B–A，每次96帧、首帧作为共用真实刷新不计时。同步计时涵盖策略费用、真实匹配与回退，不含读图、上传、导出。运行前比较全部96张缩略图，运行后比较两种学习策略所有决策、参考帧和位姿必须逐元素精确。Pumpkin还验证两组相同采样深度。全套数据还原动作须与回放相符。','', '| 片段 | 固定 Key4 FPS | 原学习 FPS | 快速相同学习策略 FPS | 相对固定 | 相对原学习 | 快速P95 ms |','|---|---:|---:|---:|---:|---:|---:|',*summary,'']))
