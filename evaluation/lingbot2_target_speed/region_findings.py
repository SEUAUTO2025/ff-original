"""Build one concise cross-clip record, separating measured compute from retrospective substitution tests."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import region_report as r

ROAD=['kitti/09','kitti/10','kitti/05']
INSIDE=['7scenes/'+s for s in ['office','stairs','redkitchen','fire','pumpkin']]
FRESH=['7scenes/chess','7scenes/heads']
METHODS={'原版 512':'native','512＋缓存优化':'fast_region.native','448＋缓存优化':'uniform_budget.w448','416＋缓存优化':'uniform_budget.w416','统一 384':'grid.uniform_384',
         '384＋缓存优化':'fast_region.uniform_384','固定两块＋浅层细读':'fast_region.fixedlinear2short_384',
         '自适应两块＋浅层细读':'fast_region.policylinear2short_384','粗网格＋间歇高分辨率探测':'probe_memory.field_384_4',
         '几何分歧选两块＋局部 DINO':'post_neural.memory2_384','选区平移＋局部 DINO':'post_neural.shift2_384',
         '地图收益选五块＋局部 DINO':'map_readout.map_5','深度收益选五块＋局部 DINO':'map_readout.depth_5',
         '位置先验选五块＋局部 DINO':'map_readout.position_5',
         '地图收益选五块＋监督深度修正':'map_readout.sensor_5',
         '地图收益选五块＋常量修正':'map_readout.scalar_5',
         '位置先验选五块＋监督深度修正':'map_readout.sensorposition_5',
         '地图收益选五块＋编译后的监督修正':'map_readout.compiledsensor_5',
         '全图监督修正':'map_readout.allcompiled_48','全图常量修正':'map_readout.allconstant_48'}


def dump(path,content):
    with NamedTemporaryFile('w',dir=path.parent,delete=False) as tmp:
        tmp.write(content)
    Path(tmp.name).replace(path)


def avg(rows,i):
    return float(np.mean([v[i] for v in rows]))


def make():
    for seq in [ROAD[-1],*INSIDE[-2:]]:r.CLIPS[seq]='region_new'
    for seq in FRESH:r.CLIPS[seq]='region_last'
    cache_file=r.OUT/'research_score_cache.json'
    cache=r.read(cache_file) if cache_file.exists() else {}
    def get(seq,method):
        folder=r.RAW/r.CLIPS[seq]/method/seq
        paths=[folder/'meta.json',folder/'poses.npy']
        if seq.startswith('7scenes/'):paths.append(folder/'depth_samples.npz')
        if not all(p.exists() for p in paths):return None
        key=(method+'/'+seq)
        ts=[p.stat().st_mtime_ns for p in [*paths,Path(r.__file__)]]
        if key not in cache or ts!=cache[key]['stamp']:
            values,issue=r.collect(seq,method,True)
            if issue:raise ValueError(f'{key}: {issue}')
            cache[key]=dict(stamp=ts,values=values)
        return cache[key]['values']
    num=lambda v,d=2:f'{v:.{d}f}'
    lines=['# LingBot-Map v2 局部计算实验结论','',
           '每段用 64 帧建立历史，再连续计时 256 帧。八段主对照包括三段 KITTI 与五段 7Scenes。Chess 和 Heads 用于最后一次跨房间确认。每帧均由 LingBot 的相机头和深度头输出位姿与深度。未启用 GCR。','',
           '## 八个片段的真实推理','',
           'FPS 按八段总帧数除以总耗时。位姿和室内质量按片段等权平均。ATE 为 Sim(3) 对齐后的米数。AbsRel 只计普通帧，F1@5cm 基于每段 64 帧、每帧 36×64 的点云样本。深度和点云采用各方法自己的关键帧统一定尺度。']
    rows=[]
    summary={}
    for title,method in METHODS.items():
        road=[get(seq,method) for seq in ROAD];indoor=[get(seq,method) for seq in INSIDE]
        if not all(v is not None for v in road+indoor):continue
        all_rows=road+indoor
        fps=1/np.mean([1/v[4] for v in all_rows])
        io=1/np.mean([1/v[5] for v in all_rows])
        vals=[fps,io,avg(road,0),avg(road,1),avg(indoor,0),avg(indoor,2),avg(indoor,3)]
        summary[method]=vals
        rows.append([title,*[num(v,3 if i in (2,3,4,5) else 2) for i,v in enumerate(vals)]])
    r.table(lines,['方法','推理 FPS ↑','含读图 FPS ↑','KITTI ATE ↓','KITTI 旋转 RPE ° ↓','室内 ATE ↓','普通帧 AbsRel % ↓','点云 F1 % ↑'],rows)
    if 'native' in summary and 'fast_region.uniform_384' in summary:
        ref=summary['native'];best=summary['fast_region.uniform_384']
        lines += [f'384 宽和缓存优化合计 {best[0]/ref[0]:.3f}× 推理加速、{best[1]/ref[1]:.3f}× 含读图加速。含读图计入解码、预处理和传入 GPU，输出保留在 GPU。显存采用独立复测，见 [工程对照](engineering_repeats.md)。','']
    lines+=['## 每块额外计算对点云的价值','',
            '每帧给 48 块中的 5 块换用已经算好的原版深度，其余保留粗预测，整段使用粗分支相机。随机列取四次，几何分歧列根据过去与当前粗深度的不一致选块。后两列用真值分别选择能改善当帧深度、能改善整段点云的块。按点云选择时逐块估计新增覆盖与错误点变化，选完后用相同体素和 F1 计算精确分数。此实验用于估计方法空间。']
    rows=[]
    for seq in INSIDE+FRESH:
        s=seq.split('/')[-1]
        path=r.OUT/f'map_utility_{s}.json'
        if not path.exists():continue
        o=r.read(path);b=o['budgets']['5']
        rows.append([s,*[num(v) if v is not None else '—' for v in [o['coarse_f1'],b['random_f1'],b.get('memory_f1'),b['gt_absrel_f1'],b['gt_map']['f1']]]])
    r.table(lines,['片段','粗图 F1','随机','历史几何分歧','按真值深度收益','按真值地图收益'],rows)
    lines+=['## 同一局部算子能补回多少细节','',
            '将冻结的局部 DINO 算子在所有候选块上分别执行，再用相同真值辅助规则在每个普通帧中挑 5 块。该列反映真实算子可达到的质量。全图精算参考使用已保存的原版深度。两种参考均在离线中访问真值。']
    rows=[]
    for seq in INSIDE:
        s=seq.split('/')[-1]; side=r.OUT/f'actual_sidecar_utility_{s}.json'
        if not side.exists():continue
        q=r.read(side); b=q['budgets']['5']
        upper=r.read(r.OUT/f'map_utility_{s}.json')['budgets']['5']['gt_map']['f1']
        rows.append([s,*[num(v) for v in [q['coarse_f1'],b['random_f1'],b['gt_map']['f1'],upper]]])
    r.table(lines,['片段','粗图 F1','局部算子＋随机','局部算子＋真值地图选块','原版深度＋真值地图选块'],rows)
    lines+=['## 冻结选择器后的真实推理','',
            '只用 Office、Stairs、RedKitchen 的既有评测片段拟合轻量线性选择器，LingBot 主干和局部特征都冻结。有监督校准和无训练对照分开记录。Fire、Pumpkin 用于迁移检查；Chess、Heads 在公式、系数和预算固定后首次评测。正式评测须将校准数据移到独立训练划分。']
    rows=[]
    for seq in INSIDE[-2:]+FRESH:
        for title,method in METHODS.items():
            if method not in ('native','fast_region.uniform_384') and not method.startswith('map_readout.'):continue
            v=get(seq,method)
            if v is None:continue
            rows.append([seq.split('/')[-1],title,num(v[0],4),num(v[2],3),num(v[3]),num(v[4]),num(v[5])])
    r.table(lines,['片段','方法','ATE m','AbsRel %','点云 F1 %','推理 FPS','含读图 FPS'],rows)
    lines+=['DINO 读出使用原生 patch embedding 和第一个冻结 DINO 块来预测局部深度残差。另一组实验用三个校准房间的传感器深度拟合 13 个特征的线性深度修正器，在选择的区域内有界修正粗深度。各方案推理时只读当前 RGB、粗预测和过去的粗关键帧。','',
            '## 可复核的判断','']
    if all(k in summary for k in ['uniform_budget.w448','fast_region.policylinear2short_384']):
        full=summary['uniform_budget.w448']
        local=summary['fast_region.policylinear2short_384']
        lines+=[f'同样约 36 FPS，均匀 448 宽的 KITTI ATE 为 {full[2]:.3f} m，室内 F1 为 {full[6]:.2f}%；两块浅层细读为 {local[2]:.3f} m、{local[6]:.2f}%。稀疏计算仍需超过按相同耗时加宽全图的对照。','']
    for title,select in [('四个未参与校准的片段',INSIDE[-2:]+FRESH),('最后确认的两个片段',FRESH)]:
        policies=['fast_region.uniform_384','map_readout.sensor_5','map_readout.scalar_5','map_readout.sensorposition_5']
        records=[[get(s,p) for s in select] for p in policies]
        if not all(all(v is not None for v in record) for record in records):continue
        baseline,trained,scalar,xy=records
        sfps=1/np.mean([1/v[4] for v in trained])
        bfps=1/np.mean([1/v[4] for v in baseline])
        lines+=[f'{title}中，地图选区配监督修正的 F1 为 {avg(trained,3):.3f}%，粗图为 {avg(baseline,3):.3f}%，同区常量为 {avg(scalar,3):.3f}%，固定位置配同一修正器为 {avg(xy,3):.3f}%。吞吐为 {sfps:.2f} FPS，对应粗图为 {bfps:.2f} FPS。','']
    complete=INSIDE[-2:]+FRESH
    dense_groups=[[get(s,p) for s in complete] for p in ['native','fast_region.uniform_384','map_readout.compiledsensor_5',
                                                          'map_readout.allcompiled_48','map_readout.allconstant_48']]
    if all(all(v is not None for v in series) for series in dense_groups):
        lines+=['### 四个未参与校准房间的实际吞吐与质量','',
                '13 个特征本来就在整幅 36×64 网格计算，因此同一修正器还需测试整图应用。全图常量使用同一批训练样本拟合的单一乘数。所有几何修正都在原版 384 宽位姿头输出之后执行。']
        rows=[]
        for title,series in zip(['原版 512','384 基线','选 5 块＋监督修正','全图监督修正','全图常量修正'],dense_groups):
            throughput=[1/np.mean([1/v[k] for v in series]) for k in [4,5]]
            rows.append([title,*[num(a) for a in throughput],num(avg(series,0),4),num(avg(series,2),3),num(avg(series,3),3)])
        r.table(lines,['方法','推理 FPS','含读图 FPS','ATE m','AbsRel %','F1 %'],rows)
        original,coarse,selected,dense,constant=dense_groups
        lines[2:2]=[
            f'四个未参与校准的房间中，384 宽模型加全图监督修正达到 {1/np.mean([1/v[4] for v in dense]):.2f} FPS，原版为 {1/np.mean([1/v[4] for v in original]):.2f} FPS。深度 AbsRel 为 {avg(dense,2):.3f}%，点云 F1 为 {avg(dense,3):.2f}%。修正器相对粗图增加 {avg(dense,3)-avg(coarse,3):.2f} 个 F1 百分点，相对单一乘数增加 {avg(dense,3)-avg(constant,3):.2f} 个百分点。原版 F1 为 {avg(original,3):.2f}%。','',
            '当前自适应选区的独立收益不足以作为论文主贡献。最值得继续验证的是让小型局部深度头学习“这次修正给后续融合地图带来了多少正确表面”。固定主干、位姿与记忆，先用相同局部头分别按深度误差和地图收益训练，与全图常量、完整修正和等耗时均匀分辨率交叉比较。','']
    lines+=['同系数在已保存的原版深度上做的选区实验见 [地图与深度目标对照](map_gain_ridge.md)。初始的训练只覆盖三个房间，现有结果可用于决定进一步研究的方向。','',
            '[八段工程和数值复核](engineering_repeats.md) · [首批五段所有分支](report.md) · [额外三段冻结候选](newclip_results.md) · [相关论文与方法定位](../../evaluation/lingbot2_target_speed/region_related_work.md)']
    dump(cache_file,json.dumps(cache,indent=2,allow_nan=False)+'\n')
    dump(r.OUT/'findings.md','\n'.join(lines).strip()+'\n')
    print(r.OUT/'findings.md',flush=True)


if __name__=='__main__':
    make()
