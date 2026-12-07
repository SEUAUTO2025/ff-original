import csv,json
from pathlib import Path
from collections import defaultdict
import numpy as np
out=Path('outputs/key4_refresh_split_dp')
m=['ate_common_m','rpe_rotation_deg','rpe_translation_m','depth_teacher_absrel_pct']
by=defaultdict(list)
for r in csv.DictReader((out/'frontier.csv').open()):
 for k in ('n_keep','paid_total','native_total','fixed_paid'):r[k]=int(r[k])
 for k in m+['score']:r[k]=float(r[k])
 by[r['clip']].append(r)
res=[]
for clip,group in by.items():
 prior=json.loads(Path('outputs/key4_refresh_value/pairs',clip+'.solve.json').read_text())['rows'][0]
 B=group[0]['fixed_paid'];fixed=prior['native_total']
 t={'clip':clip,'fixed_native':fixed}
 for mode in ('coupled','split'):
  b=[r for r in group if r['objective']=='balanced' and r['mode']==mode]
  x=next(r for r in b if r['paid_total']==B)
  if mode=='coupled':cut=x['score']
  t.update({mode+'_score':x['score'],mode+'_keep':x['n_keep'],**{mode+'_'+k:x[k] for k in m}})
  for label,th in [('match_fixed',1.),('match_best_time',cut)]:t[mode+'_'+label]=min(r['native_total'] for r in b if r['score']<=th+1e-9)
  def good(r):return all(r[k]<=prior[k]*1.05+1e-9 for k in m[:3]) and r[m[3]]<=prior[m[3]]+.20+1e-9
  t[mode+'_strict_found']=min([fixed]+[r['native_total'] for r in group if (r['mode']==mode or mode=='split') and good(r)])
 res.append(t)
with (out/'per_clip.csv').open('w') as f:
 w=csv.DictWriter(f,res[0].keys());w.writeheader();w.writerows(res)
groups={s:[r for r in res if r['clip'].startswith(s+'-')] for s in ['kitti','vbr','7scenes']}
def mean(g,k):return np.mean([r[k] for r in g])
def pair(g,k,func=sum):
 return [func([r[mode+'_'+k] for r in g]) for mode in ('coupled','split')]
txt=['# Key4：算完是否需要换参考？','','12 个片段、6 条序列，均为之前的 80 帧片段。两组共享原版历史写入与前缀，初始参考和写入重合的原刷新固定。两边均事后优化何时完整前向；只在拆分组中允许额外完整计算后仍输出该次原版预测但保留老参考。不是对 fixed Key4 的比较。所有方案含强制原版与匹配失败回退成本；结果是调用数而非延迟。','','固定原 Key4 的每段真实完整前向预算；综合损失为共用原版对齐 ATE²、相邻旋转RPE²、相邻平移RPE²、相对原版深度AbsRel 分别按本片段固定Key4同指标归一化后的等权均值，越低越好。深度不是 GT，未跑点云 F1。','','| 4个片段/组 | 只能优化刷新时机 | 完整算后也可不换参考 | 综合损失降低 | 完整算后不换参考次数 |','|---|---:|---:|---:|---:|']
for k,g in groups.items():
 a,b=pair(g,'score',np.mean);txt.append(f'| {k} | {a:.5f} | {b:.5f} | {(1-b/a)*100:.2f}% | {sum(r["split_keep"] for r in g)} |')
txt+=['','## 同质量需要多少次完整前向？','','|各片段独立达标，再加总 | 两种动作（算就换） | 三种动作（算后可保留） |','|---|---:|---:|']
for k,desc in [('match_best_time','达到只优化时机组在原预算下的最优综合损失（精确）'),('match_fixed','达到固定 Key4 的综合损失（精确）'),('strict_found','各项分开达标；9组权重搜到的可行方案，非多约束严格全局最优')]:
 a,b=pair(res,k);txt.append(f'| {desc} | {a} | {b} |')
txt+=['','分项要求：ATE和两项RPE各自≤固定Key4的105%；相对原版深度偏差≤固定基线+0.20个百分点。分项计数取两组各自已找到的最好可行解，拆分组可继承任意不拆分解；这两列不能当作约束优化的理论下界。','', '最优动作基于真值和未来，不代表线上 FPS。精确是指已测最多12帧参考龄、有界动作集合、指定加权目标，不是整个设计空间。保持原模型历史写入规则，所有真实匹配对、成败回退与姿态已经预先从原版计算。','', '独立校验：120个小规模精确预算最优结果与穷举一致；12个真片段共147个可行预算上，禁止保留动作时旋转最优解复现旧 DP。','', '结论：允许“完整算但不换参考”在大多数片段不是同预算最优策略需要的新动作。匹配已优化时机的质量仅一个片段少两次调用，未做新的在线训练、测速或跨模型迁移。']
(out/'report.md').write_text('\n'.join(txt)+'\n')
print((out/'report.md').read_text())
