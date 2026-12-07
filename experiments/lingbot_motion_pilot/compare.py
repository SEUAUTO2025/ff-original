"""Summarize paired test outcomes; a positive 'wins' count means lower error."""
import csv,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[2]/'outputs/lingbot_motion_pilot'
rows=list(csv.DictReader((p/'clips.csv').open()))
by=defaultdict(dict)
for r in rows:by[(r['scene'],r['start'])][r['method']]=r
lines=['# 运动校正的配对比较（7Scenes）','','差值 = 正确运动校正减去对照，负值表示正确方向的误差较低。每个场景两个固定片段；片段不是独立重复试验，不推断显著性。均为几何真值辅助诊断。','','| 对照 | ATE 差 (mm) | 旋转 RPE 差 (°) | AbsRel 差 (百分点) | 旋转胜出片段 | 深度胜出片段 |','|---|---:|---:|---:|---:|---:|']
for b in ('native','existing','warp','base','generic','flip','axis_swap'):
 ds=np.array([[float(v['motion'][k])-float(v[b][k]) for k in ('ate_m','rpe_deg','absrel_pct')] for v in by.values()])
 a,r,z=ds.mean(0);win=(ds<0).sum(0)
 lines.append(f'| {b} | {a*1000:+.2f} | {r:+.4f} | {z:+.3f} | {win[1]}/{len(ds)} | {win[2]}/{len(ds)} |')
lines+=['','各房间正确运动校正与等容量通用校正的差值：','','| 场景 | ATE 差 (mm) | 旋转 RPE 差 (°) | AbsRel 差 (百分点) |','|---|---:|---:|---:|']
for scene in sorted(set(k[0] for k in by)):
 ds=np.array([[float(v['motion'][k])-float(v['generic'][k]) for k in ('ate_m','rpe_deg','absrel_pct')] for (name,st),v in by.items() if name==scene])
 a,r,z=ds.mean(0);lines.append(f'| {scene} | {a*1000:+.2f} | {r:+.4f} | {z:+.3f} |')
(p/'paired.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
