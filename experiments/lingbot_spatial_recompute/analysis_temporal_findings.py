"""Temporal mask selectivity, implementation cost and two-stage propagation for findings.md."""
from collections import defaultdict
import csv
import re

from analysis_findings import DOUBLE, SINGLE, ds_name, fmt, mean, pairs_ref, read, shortscene, signed, suite_name, table


def csv_rows(path):
    if not path.is_file():return []
    with path.open() as f:return list(csv.DictReader(f))


def pair(out, group, scene, pols):
    paths=[out/'runs'/group/p/scene/'meta.json' for p in pols]
    if not all(p.is_file() for p in paths):return False
    metas=[read(p) for p in paths]
    return all(pairs_ref(m,metas[0],False) for m in metas[1:])


def temporal_section(out,rows):
    lines=['## 时间选区与位姿抖动','',
           '每帧获得四个对照输出，每个对照仅将四分之一图像位置换成教师特征。四种选区各有 25% 概率被选，单帧输出的分布相同。相邻帧则分别沿用同一区域、强制换区，或各自独立抽取。枚举全部 16 个前后组合，即可计算每种策略的相机相邻运动误差。']
    evidence=csv_rows(out/'temporal_mask/results.csv')
    groups=defaultdict(dict)
    for e in evidence:
        if e['reference']=='GT' and e['pairs']=='ordinary_ordinary':
            groups[e['sequence'],e['start'],e['frames'],e['family'],e['schedule']][e['metric']]=e
    measurements=[];signs=defaultdict(list)
    for (scene,start,frames,family,sched),group in sorted(groups.items()):
        if not {'rotation_deg','translation_m'}<=group.keys():continue
        rot=group['rotation_deg'];tra=group['translation_m']
        signs[ds_name(scene)].append(float(rot['switch_minus_same_rmse'])>0)
        ci='—' if not rot['ci_low'] else f"[{float(rot['ci_low']):.3f}, {float(rot['ci_high']):.3f}]"
        measurements.append([ds_name(scene)+' '+shortscene(scene),f'{start} 起 {frames} 帧','连续象限' if family=='quadrant' else '2×2 分格四相位',
                             f"{rot['n_pairs']}/{rot['n_intervals']}",f"{float(rot['same_rmse']):.3f}",f"{float(rot['switch_rmse']):.3f}",
                             f"{float(rot['independent_rmse']):.3f}",f"{signed(float(rot['switch_minus_same_rmse']))} {ci}",
                             signed(float(tra['switch_minus_same_rmse']),4)])
    if measurements:
        by_source='，'.join(f'{dataset} {sum(v)}/{len(v)}' for dataset,v in sorted(signs.items()))
        lines+=['',f'强制换区时旋转误差升高的片段和选区组合为 {by_source}。每个组合只涉及一段短视频。']
        table(lines,['数据集与序列','片段','四种选区','普通帧对/关键帧区间','沿用旋转 °','换区旋转 °','独立旋转 °','换区 − 沿用旋转 ° [95%区间]','换区 − 沿用平移 m'],measurements)
        lines+=['','表内均与数据集真值比较。95% 区间只在该片段内按关键帧区间配对重采样。连续象限集中于一片区域，分格四相位覆盖全图，两种选区单列。']
        ctl=[e for e in evidence if e['pairs']!='ordinary_ordinary']
        if ctl:lines+=['',f"负对照也符合预期。只要帧对包含完整关键帧，沿用与换区的最大 RMS 差为 {max(abs(float(e['switch_minus_same_rmse'])) for e in ctl):.2g}（各项原单位）。"]
    else:lines+=['','等边际选区的相邻帧计算尚待完成。']
    lines+=['','**真实运行。** 每个网格取一个点，同一随机种子、预算、层和关键帧表配对。固定策略在两个关键帧之间沿用选区，逐帧策略每帧重选；两者每帧都执行一次随机抽样。缓存版在选区固定时复用锚帧侧的稀疏计算。下表使用真实模型推理耗时和 GT 相邻帧误差。']
    pattern=re.compile(r'sparse_recompute\.(.*?)(streamfixed|streamfresh)([48])s(\d+)_(first|two)_512')
    pools=defaultdict(dict); lookup={(r['group'],r['scene'],r['policy']):r for r in rows}
    for r in rows:
        m=pattern.fullmatch(r['policy'])
        if m is None:continue
        pref,mode,den,seed,sched=m.groups()
        cache='cached-' in pref
        context=pref.replace('cached-','')
        kind='cached' if cache else ('fixed' if mode=='streamfixed' else 'fresh')
        pools[r['group'],r['scene'],context,den,seed,sched][kind]=r
    actual=[]
    for (group,scene,context,den,seed,sched),arms in sorted(pools.items()):
        fresh=arms.get('fresh');fixed=arms.get('fixed');cached=arms.get('cached');single=lookup.get((group,scene,SINGLE))
        if fixed is None or (fresh is None and cached is None):continue
        if not pair(out,group,scene,[r['policy'] for r in arms.values()] + ([SINGLE] if single else [])):continue
        for mode,control,cand in [('固定 / 逐帧',fresh,fixed),('缓存固定 / 固定',fixed,cached)]:
            if not control or not cand:continue
            delta=lambda k:float(cand[k])-float(control[k])
            displayed=(context or '稀疏')+' '+{'first':'单段','two':'双段'}.get(sched,sched)
            actual.append([suite_name(group),ds_name(scene)+' '+shortscene(scene),f'{displayed} 1/{den} s{seed}',mode,
                           f"{float(cand['fps']):.2f}/{float(control['fps']):.2f}",f"{float(cand['fps'])/float(control['fps']):.3f}×",
                           f"{float(cand['fps'])/float(single['fps']):.3f}×" if single else '—',
                           signed(delta('ordinary_pair_rpe_deg')),signed(delta('rpe_rotation_deg')),signed(delta('ordinary_pair_rpe_m'),4),
                           signed(delta('ate_m')),signed(delta('f1_5cm_pct'),2) if cand.get('f1_5cm_pct') else '—'])
    if actual:
        table(lines,['实验','片段','预算/种子','候选 / 对照','FPS 候选/对照','相对对照','候选相对单段','Δ普通帧旋转 °','Δ全段旋转 °','Δ普通帧平移 m','ΔATE m','ΔF1 百分点'],actual)
    else:lines+=['','真实固定/逐帧或缓存固定/固定的同种子配对尚未完成。']
    lines+=['','TAPE 已在视频扩散模型中沿时间平滑 token 重要性以抑制选区抖动。这里待验证的几何问题是：控制每一帧选区的边际分布后，跨帧选区相关性对相邻 SE(3) 运动误差的影响能否转化为实际吞吐及精度收益。[TAPE 原文](https://arxiv.org/abs/2605.17837)']
    return lines


def rollout_section(out,rows):
    p=out/'rollout/audit.json'
    if not p.is_file():return []
    data=read(p);scene={tuple(x) for x in data['check_scenes']}
    if scene&{tuple(x) for x in data['train_scenes']}:raise ValueError('New rollout check overlaps its fit data')
    lines=['## 第二段复用误差如何累积','',
           f"在 {len(data['train_scenes'])} 个外部场景拟合秩 {data['rank']} 的校正，再在独立于这次校正拟合的 {len(scene)} 个外部场景检查第二段输出。总误差由两部分相加：当前区段自身的近似误差，以及前面跳算改变了区段输入产生的误差。交叉项为两者内积乘二，再除以总误差平方和。负值表示两项有抵消。"]
    role_rows=[]
    for role,name in [('patch','图像位置'),('cam','相机 token'),('reg','寄存器 token')]:
        rr=[r for r in data['rows'] if r['role']==role]
        if {(r['dataset'],r['scene']) for r in rr}!=scene:continue
        col=lambda k:mean([r[k] for r in rr])
        role_rows.append([name,fmt(col('cross_energy_frac')),f"{100*col('conditional_native_recovery'):.2f}%",f"{100*col('rollout_native_recovery'):.2f}%"])
    table(lines,['目标','带符号交叉项','仅修当前段误差后的原版特征恢复率','针对累计误差拟合后的原版特征恢复率'],role_rows)
    lines+=['','恢复率衡量相对未校正双段复用消除的特征平方误差。只修当前段可能破坏原有抵消。能否改善位姿由下面同片段、同秩、同类 token 的真实推理检验。']
    pattern=re.compile(r'rollout_correct\.(conditional|rollout)(\d+)_(all|patch)_512')
    groups=defaultdict(dict);lookup={(r['group'],r['scene'],r['policy']):r for r in rows}
    for r in rows:
        m=pattern.fullmatch(r['policy'])
        if m:
            mode,rank,scope=m.groups();groups[r['group'],r['scene'],rank,scope][mode]=r
    summary=[]
    for (group,scene,rank,scope),arms in sorted(groups.items()):
        if set(arms)!= {'conditional','rollout'}:continue
        c,t=arms['conditional'],arms['rollout'];b=lookup.get((group,scene,DOUBLE));s=lookup.get((group,scene,SINGLE))
        attached=[r['policy'] for r in (c,t,b,s) if r]
        if not pair(out,group,scene,attached):continue
        summary.append([suite_name(group),ds_name(scene)+' '+shortscene(scene),f"{rank} / "+{'all':'全部','patch':'图像位置'}[scope],
                    fmt(float(s['rpe_rotation_deg'])) if s else '—',fmt(float(b['rpe_rotation_deg'])) if b else '—',
                    fmt(float(c['rpe_rotation_deg'])),fmt(float(t['rpe_rotation_deg'])),signed(float(t['ate_m'])-float(c['ate_m'])),
                    signed(float(t['f1_5cm_pct'])-float(c['f1_5cm_pct']),2) if c.get('f1_5cm_pct') else '—',
                    f"{float(t['fps']):.2f} / {float(c['fps']):.2f}"])
    if summary:
        table(lines,['实验','片段','秩/校正对象','单段旋转 °','双段旋转 °','仅修当前段旋转 °','修累计误差旋转 °','累计较当前 ΔATE m','累计较当前 ΔF1 百分点','FPS 累计/当前'],summary)
    else:lines+=['','同秩、同片段的两种真实校正结果尚待完成。']
    return lines
