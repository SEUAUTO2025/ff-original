"""Make cross-backbone results from the independently scored, paired tables."""
import json
from pathlib import Path
from statistics import mean, harmonic_mean
from score_common import OUT

METHODS = [
    ('full','原版逐帧'), ('matching','只匹配'), ('fixed','逐帧补中心'),
    ('border','逐帧轮换边角'), ('guided','逐帧补缺口'), ('gate_guided','缺口超过 2% 时补算'),
    ('quarter_border','每四帧轮换边角'), ('quarter_guided','每四帧补缺口'),
    ('burst_guided','按缺口分配四分之一预算'), ('quarter_memory','每四帧补缺口并复用补点'),
    ('quarter_border_memory','每四帧轮换边角并复用补点'), ('key4','每四帧做一次完整关键帧')]
SCENES = ('pumpkin_seq-07','fire_seq-03','chess_seq-03')
MODELS = {'ling':'LingBot-Map v2','abot':'ABot-Recon'}

def get_metrics(model, method, pointrows, performance):
    name = 'gated' if (model,method)==('abot','gate_guided') else method
    rows={r['scene']:r for r in performance if Path(r['file']).stem==name}
    if not all(s in rows for s in SCENES):
        return None
    items=[rows[s] for s in SCENES]
    if any(r['file'] not in pointrows for r in items):
        return None
    points=[pointrows[r['file']] for r in items]
    return dict(fps=harmonic_mean([r['fps'] for r in items]),
                new_f1=mean([p['new']['f1_pct'] for p in points]),
                seen_f1=mean([p['seen']['f1_pct'] for p in points]),
                ate_cm=mean([r['ate_m']*100 for r in items]),
                p95=mean([r['p95_ms'] for r in items]),
                clips=[dict(scene=s, fps=r['fps'], nruns=len(r['repeat_fps']), ate_cm=100*r['ate_m'], new_f1=p['new']['f1_pct'], seen_f1=p['seen']['f1_pct'],calls=r['roi_calls'], tracked=r['tracked']) for s,r,p in zip(SCENES,items,points)])


def main():
    geom=json.loads((OUT/'geometry/regional_points.json').read_text())
    points={r['path']:r for r in geom}
    fused={(r['model'],r['scene'],r['method']):r for r in json.loads((OUT/'geometry/fused.json').read_text())['rows']}
    tables={}
    text=['# 两个流式重建模型的局部补算实验','',
          '7Scenes 的 Pumpkin、Fire、Chess 各一个连续片段。每段预热 16 帧、评分 80 帧，共用每段 70 个普通帧的几何评分集合。各方法都为每个评分帧输出位姿和深度。头八帧初始化，默认每八帧按计划做一次完整更新。key4 对照每四帧更新。跟踪失败触发完整推理回退。', '',
          '候选方案用 RGB 匹配和 PnP 估计位姿，将已有几何投到当前画面。引导选区依据在线估计的几何覆盖和光度一致性，在可选窗口中选择支持不足像素最多的一块，覆盖约六分之一视野，运行该模型的编码器、重建骨干和深度或点云头。固定中心与轮换边角采用相同局部模型。ABot 的混合版本只在关键帧和回退帧写入主缓存。','',
          '## 三段汇总','',
          '| 模型 | 方法 | FPS ↑ | 相对原版 | P95 延迟 ms ↓ | ATE cm ↓ | 新面 F1 ↑ | 已见面 F1 ↑ |',
          '|---|---|---:|---:|---:|---:|---:|---:|']
    for model,label in MODELS.items():
        perf=json.loads((OUT/model/'comparison.json').read_text())
        table={}
        for mode,method in METHODS:
            r=get_metrics(model,mode,points,perf)
            if r is None:
                continue
            table[mode]=r
            r['speedup']=r['fps']/table['full']['fps']
            key='gated' if (model,mode)==('abot','gate_guided') else mode
            maps=[fused.get((model,s,key)) for s in SCENES]
            if all(maps):
                for region in ('entire','novel','gt_observed_rays'):
                    r[f'fused_{region}']=mean(m[region]['f1_pct'] for m in maps)
            text.append(f"| {label} | {method} | {r['fps']:.1f} | {r['speedup']:.2f}× | {r['p95']:.1f} | {r['ate_cm']:.2f} | {r['new_f1']:.2f} | {r['seen_f1']:.2f} |")
        tables[model]=table
    text.extend(['','FPS 取各片段和各轮总处理帧数除以总计时，使用一张 RTX PRO 6000 的稳定运行时间，包含匹配、回退、局部计算、投影和同步，图像解码与预处理在计时前完成。P95 为各片段各轮的 P95 均值。ATE 是各片段全 80 帧 Sim(3) 对齐后的平移 RMSE，再对三段取算术平均。','','新表面指相对所有此前计划关键帧都确定处于视野外或被遮挡的有效真值深度点。此标签仅用于评分。F1 是当前视角反投影后的三维点在 5 cm 内的双向最近邻 F1，先按段累计普通帧的点数，再按场景等权平均。每种骨干各片段以原版预热关键帧定一次尺度。无预测的真值点保留在召回分母。','', '## 每段结果','', '| 模型 | 场景 | 方法 | FPS | 耗时轮数 | ATE cm | 新面 F1 | 已见面 F1 | 实际补算帧 / 成功匹配帧 |', '|---|---|---|---:|---:|---:|---:|---:|---:|'])
    for model,table in tables.items():
        for i,s in enumerate(SCENES):
            for mode,method in METHODS:
                if mode not in table:continue
                c=table[mode]['clips'][i]
                text.append(f"| {MODELS[model]} | {s} | {method} | {c['fps']:.1f} | {c['nruns']} | {c['ate_cm']:.2f} | {c['new_f1']:.2f} | {c['seen_f1']:.2f} | {c['calls']} / {c['tracked']} |")
    text.extend(['','## 实验范围','','这三段用于验证补算位置、频率和跨帧复用的作用。片段预先选定，分别有 6.52%、1.43%、1.41% 的有效深度像素属于新表面。新表面多在边缘，固定四角轮换可以检验单纯边缘偏好带来的收益。两种模型共用决策规则，局部神经分支按各自架构实现。完整长序列精度和其他数据集的泛化仍待验证。','', '[逐帧局部三维评分](geometry/regional_points.md) · [标签定义](geometry/README.md) · [ABot 后续关键帧与尺度检查](abot/state_and_scale.md)'])
    text.extend(['', '## 短片段融合地图', '',
                 '将全部评分帧按各自预测位姿和预测内参融合，坐标系只用最后一个预热关键帧对齐。统一按 2 cm 体素取质心，在 5 cm 内做双向最近邻评分。新面子图由普通帧中真值标为新显露的射线组成，允许同一物体在多帧中出现。整图使用所有有预测支持的射线。表中为三段等权平均。','',
                 '| 模型 | 方法 | 整图 F1 ↑ | 新面子图 F1 ↑ |','|---|---|---:|---:|'])
    for model,table in tables.items():
        for mode,method in METHODS:
            r=table.get(mode,{})
            if 'fused_entire' in r:
                text.append(f"| {MODELS[model]} | {method} | {r['fused_entire']:.2f} | {r['fused_novel']:.2f} |")
    text.extend(['','[各段融合点云精确率、召回率和 F1](geometry/fused.md)'])
    if all('key4' in t and 'quarter_memory' in t for t in tables.values()):
        ling,abot=tables['ling'],tables['abot']
        decision=[
            '每四帧完整更新一次、其余帧用匹配输出，在这三个片段上同时超过局部补算加缓存的速度和新表面质量。'
            f"相对原版，LingBot 加速 {ling['key4']['speedup']:.2f}×，ABot 加速 {abot['key4']['speedup']:.2f}×。"
            '原版逐帧推理仍有最高的新表面质量。','',
            '相同窗口预算和点缓存下，引导选区相对轮换四角带来的新表面融合 F1 增益为 '
            f"LingBot {ling['quarter_memory']['fused_novel']-ling['quarter_border_memory']['fused_novel']:.2f} 个百分点、"
            f"ABot {abot['quarter_memory']['fused_novel']-abot['quarter_border_memory']['fused_novel']:.2f} 个百分点。"
            '每四帧完整更新还改善了随后的快速帧。在双方都按计划走快速路径的 60 帧中，两个模型的三个片段上，它对新面深度的 5 cm 命中率均领先。','',
            '[速度与质量图](speed_quality.png) · [关键策略的融合点云对照](geometry/final_quality.md) · [公共普通帧复核](shared_ordinary.json)',''
        ]
        text[2:2]=decision
    (OUT/'results.md').write_text('\n'.join(text)+'\n')
    (OUT/'results.json').write_text(json.dumps(tables,indent=2))

if __name__=='__main__':main()
