from pathlib import Path
import csv,json,numpy as np
out=Path('outputs/key4_refresh_value')
def data(name):return list(csv.DictReader((out/name).open()))
def mean(rows,key):return np.mean([float(r[key]) for r in rows])
def total(rows,key):return sum(int(r[key]) for r in rows)
orows=data('oracle.csv'); cr=data('causal.csv'); m=data('single_refresh.csv');fr=data('frontier.csv');audit=data('audit.csv');rule=json.loads((out/'selection.json').read_text());groups=['kitti','vbr','7scenes']
txt=['# Key4：额外刷新值多少钱','',f'6 条不同序列，各两个 80 帧片段；固定 Key4 与归档逐帧对照涵盖 {total(audit,"frames")} 帧，最大位姿元素偏差 {max(float(a["abs_pose_diff_max"]) for a in audit):.6g}。保留完整原前缀、写入策略、原分辨率；仅片段起点强制共享已有计划刷新。','', '## 固定完整前向次数：原 Key4 → 事后安排','', '事后安排使用真值旋转与原版深度，各自按原 Key4 误差归一化等权优化，未优化平移或ATE。全部短窗 ATE 使用相同原版拟合的 Sim(3)。深度为相对原版逐像素 AbsRel，非 GT。','', '| 数据集（每套四段） | 旋转 RPE ° | 平移 RPE m | ATE m | 深度偏差 % |','|---|---:|---:|---:|---:|']
for g in groups:
 base=[x for x in orows if x['dataset']==g and x['policy']=='fixed_key4']
 joint=[x for x in orows if x['dataset']==g and x['policy']=='joint_oracle_1.0' and x['base_paid']==x['paid']]
 txt.append('| '+g+' | '+' | '.join(f'{mean(base,k):.4f} → {mean(joint,k):.4f}' for k in ('angle','trans','ate','depth'))+' |')
txt+=['','## 降低预算：事后选择的可行解','', '额外完整前向含回退；完整前向总数还包括必须的历史写入和共同首帧。下列对每个片段分别取已找到的最省调用的可行方案，要求片段 ATE、相邻平移及旋转均不高于固定基线的105%，深度偏差增加不超过0.20个百分点。目标组合和方案都使用事后信息，只说明存在性，非可部署的FPS。未找到更省方案的保留固定基线。','', '| 数据集 | 完整调用数合计：原版Key4→选优 | 额外调用数合计 | 确实少算的片段 |','|---|---:|---:|---:|']
for g in groups:
 base=[x for x in orows if x['dataset']==g and x['policy']=='fixed_key4']; n=p=wins=0
 for x in base:
  a=[y for y in fr if y['clip']==x['clip'] and y['near_quality']=='True']; bn=int(x['native']);bp=int(x['paid'])
  new=min([(int(y['native']),int(y['paid'])) for y in a]+[(bn,bp)])
  n+=new[0];p+=new[1];wins+=int(new[0]<bn)
 txt.append(f'| {g} | {total(base,"native")} → {n} | {total(base,"paid")} → {p} | {wins}/{len(base)} |')
txt+=['','## 可在线执行的对照','',f'在 KITTI 09、chess 和 Diag 的两段上按预定质量约束冻结规则：{rule["name"]}；候选中有满足质量且少算的规则：{rule["discovery_passed"]}。若无，age4无额外覆盖率判断仅作固定阴性对照。下面是独立序列 KITTI 07、fire、Spagna（各两段），没有按留出集结果换策略。每次写入也更新匹配参考；阈值若非0，使用上一成功匹配的覆盖率，无需 GT、教师或未来帧。','', '| 数据集 | 完整前向次数 | 旋转 RPE ° | 平移 RPE m | ATE m | 深度偏差 % |','|---|---:|---:|---:|---:|---:|']
for g in groups:
 base=[x for x in cr if x['dataset']==g and x['policy']=='fixed' and x['split']=='heldout'];new=[x for x in cr if x['dataset']==g and x['policy']==rule['name'] and x['split']=='heldout']
 txt.append(f'| {g} | {total(base,"native")} → {total(new,"native")} | '+' | '.join(f'{mean(base,k):.4f} → {mean(new,k):.4f}' for k in ('angle','trans','ate','depth'))+' |')
txt+=['','## 单卡速度（真实在线，不是回放计数）','','每个留出序列的第二段，独立流交错测 A–B–B–A。GPU 输入预载，包含匹配/回退/参考构建，排除外部读图、上传、导出；每次剔除共同首帧，实测 79 帧。与完整序列 FPS 不宜直接比较。','', '| 序列 | 固定 Key4 FPS | 当前规则 FPS | 相对固定 Key4 | P95 ms：固定→新规则 |','|---|---:|---:|---:|---:|']
for f in sorted((out/'timing').glob('*.json')):
 if '.partial.' in f.name:continue
 d=json.loads(f.read_text());a=d['summary']['fixed'];b=d['summary']['adaptive'];txt.append(f'| {d["scene"]} | {a["fps"]:.2f} | {b["fps"]:.2f} | {d["ratio"]:.3f}× | {a["p95_ms"]:.2f} → {b["p95_ms"]:.2f} |')
txt+=['','## 补充核查','',f'总计 {len(m)} 次单刷新移除干预，直接撤掉后若跟踪失败，仍执行真实回退。保存按帧相邻旋转平方误差及相对深度误差变化，见 single_refresh.csv。所有分数可按片段、预算、基线或匹配覆盖率查看；原始日程在 pairs/*.solve.json。','', '局限：事后选优使用真值和未来帧，最长匹配间隔12帧，最多只测试两个位置；排除超出窗口看不到的结果。深度是与原版的一致性，不能据此声称点云与真值无损。结果是这批片段的对照，不是完整数据集成绩。']
(out/'report.md').write_text('\n'.join(txt)+'\n')
