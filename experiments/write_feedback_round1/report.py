import csv,json
from collect import OUT
def read(f):
    with (OUT/f).open() as h:return list(csv.DictReader(h))
def main():
    su=read('summary.csv');detail=read('by_scene.csv');rows=read('all_events.csv')
    def rec(split='held',target='delta_px',m='aug'):
        return next(r for r in su if r['split']==split and r['target']==target and r['metric']==m and r['exact']=='True')
    def num(r,k):return f'{float(r[k]):.3f}'
    aggregate={s:json.loads((OUT/(s+'_counts.json')).read_text()) for s in ('fit','held','secondary')}
    layers=['# 上一次真实读出能否预警下一次省写的风险？','','**主结论**　当前网络位姿与图像 PnP 的分歧对下一次局部漂移只有弱预测性。加入当下分歧的校准模型未超过计时、运动与历史基线，室内还出现负相关。现有证据不足以用这个信号调节历史写入率。','','## 对照和时间顺序','',
    '每个事件有三个时间点。r 是候选省写前的最后一次真实网络读出，j 是匹配成功并省写的时刻，u 是省写后的第一次真实读出，满足 r < j < u。只保留 clock、native_matched 和 Age4 在 r、u 都真实读出、两种匹配路线在 j 同时匹配成功、Age4 在 j 真写的事件。主表进一步要求 r、u 的动作名称一致，r 至 u 期间两条匹配路线的逐帧动作一致。',
    '',
    '在 r 处，从该路线实际使用的上个匹配参考取原图角点与档案的 36×64 深度，通过当前原图的 LK 轨迹、RANSAC PnP 和重投影共识得到独立相对位姿。用网络读出的相对位姿和 PnP 位姿分别投影同一组内点，取中位像素位移作为原始分歧。另保存深度归一化平移、旋转、运动幅度和支持率。额外计算在 CPU 上，本次未测在线 FPS。档案压缩了深度，当前 PnP 与在线全分辨率深度会有差别。',
    '',
    '标签比较 clock 与 native_matched 在 r→u 的相对位姿，把相同参考三维点投影到 u，取中位像素差。这样可以消除先前累积的常量世界坐标偏差。另评估相对 GT 的有符号平移、旋转额外损失和 u 对 r 的深度偏差增量。两条路线可能已积累不同的记忆，像素差反映两条闭环运行的局部差异。',
    '',
    '训练只用 KITTI 06、7Scenes Stairs、VBR Diag。冻结后测试六条不同视频，再在另外三条视频检查另一种写入干预。模型、指标、阈值和切分保存在 locked.json。','','## 样本','','|集合|视频|已成功省写|三路共同读出|严格动作交集|有当前图像分歧|主表事件 / 视频|','|---|---:|---:|---:|---:|---:|---:|']
    for split in ('fit','held','secondary'):
        v=list(aggregate[split].values());res=rec(split)
        layers.append('|'+split+'|'+str(len(v))+'|'+'|'.join(str(sum(r[k] for r in v)) for k in ['total','common_read','all_same_action','feature'])+f'|{res["events"]} / {res["scenes"]}|')
    layers+=['','主表各方法共用相同事件，每个视频至少 8 个事件，各视频等权。留出 Ciampino 只有 1 次候选，另一种干预的 Campus 只有 5 次，均保留在原始数据。缺少滞后读数的启动帧未进入配对。','',
    '## 同一视频内部的风险排序','','AUC 用于区分该视频中高于中位数的风险，随机排序为 0.5。Spearman ρ 越大，预测越有用。循环置换保留视频内的时间结构，表中单侧 p 为描述性统计，多组探针共享同样的事件。GT 两列为对有符号额外损失的 ρ。','',
    '|信号|局部像素漂移 ρ|AUC|相邻事件变化 ρ|循环置换 p|GT 平移 ρ|GT 旋转 ρ|深度增量 ρ|','|---|---:|---:|---:|---:|---:|---:|---:|']
    names={'scene_only':'仅场景常数','time':'经过帧数','clock':'计时控制','motion':'计时＋运动','ema_fixed':'历史分歧平滑均值','base':'计时＋运动＋历史分歧','lag':'基线＋上一次真实读出分歧','fixed':'当前原始像素分歧','novelty':'当前/过去平滑分歧','aug':'基线＋当前分歧（冻结预测器）','control_native':'以 native_matched 反馈替换（仅诊断）','control_age4':'以 Age4 反馈替换（仅诊断）'}
    for m,name in names.items():
        x=rec(m=m);layers.append('|'+name+'|'+'|'.join([num(x,k) for k in ['rho','auc','rho_change','p_cyclic']]+[num(rec(target=t,m=m),'rho') for t in ['gt_trans_extra','gt_rot_extra','depth_growth']])+'|')
    layers+=['','|主留出视频|事件|原始像素分歧 ρ|计时＋运动＋历史 ρ|加入当前分歧 ρ|','|---|---:|---:|---:|---:|']
    dd=[r for r in detail if r['split']=='held' and r['target']=='delta_px' and r['exact']=='True']
    for s in sorted(set(x['scene'] for x in dd)):
        rs={x['metric']:x for x in dd if x['scene']==s}
        layers+=['|'+s+'|'+rs['fixed']['n']+'|'+'|'.join(num(rs[m],'rho') for m in ['fixed','base','aug'])+'|']
    sx=rec('secondary',m='aug');sf=rec('secondary',m='fixed');sb=rec('secondary',m='base')
    layers+=['',f'第三批视频的干预保留轻量状态、略去空间页。按相同门槛，在 {sx["scenes"]} 个视频、{sx["events"]} 次事件上，原始分歧 / 基线 / 加入当前分歧的 ρ 为 {num(sf,"rho")} / {num(sb,"rho")} / {num(sx,"rho")}。','',
    '## 能否归因到本次写入？','']
    nin=sum(r['split']=='held' and float(r['identical_start'])!=0 for r in rows)
    layers+= [f'六个留出视频各提供一个具有完全相同前史的首个分叉，共 {nin} 次。每个视频只有一次，无法同时控制静态场景并估计视频内排序。后继事件可检验提前预警能力，无法单独估计在这一处多写一次的收益。深度与 native_matched 的差异也不能直接换算成真实点云质量。','']
    if (OUT/'no_omission_paid.json').exists():
        q=json.loads((OUT/'no_omission_paid.json').read_text());layers+=['额外用未发生省写的近邻时间段作负对照，按同视频、区间长度（±1 帧）、此前可见运动量与时间距离配对。若只允许一对相邻真实读出，只有一对可匹配。允许两个端点间最多两个正常付费读出后，得到下表。两类区间的付费动作数量不同，因此下表仅用于诊断。','','|视频|配对事件|有省写 ρ|未省写 ρ|有省写漂移中位数 px|未省写中位数 px|','|---|---:|---:|---:|---:|---:|']
        for s,v in q.items():layers+=['|'+s+'|'+str(v['n'])+'|'+'|'.join(f'{v[k]:.3f}' for k in ['skip_rho','control_rho','median_skip_px','median_placebo_px'])+'|']
    layers+=['','## 判定','','预注册门槛为局部漂移 ρ ≥ 0.30，同时比计时＋运动＋历史提高 ≥ 0.10，比滞后一轮提高 ≥ 0.05，并在至少两个数据域看到实际损失方向一致。留出结果未通过，未排 GPU。']
    (OUT/'report.md').write_text('\n'.join(layers)+'\n')
if __name__=='__main__':main()
