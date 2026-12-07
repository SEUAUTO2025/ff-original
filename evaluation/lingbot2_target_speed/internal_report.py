"""Pair the new experiments against raw native and uniform baselines on matched frames."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import region_report as report

OUT=report.ROOT/'outputs/lingbot2_internal_compute'
OFFICIAL=OUT/'inputs'
REFERENCE_ROOT=report.BASE
ROAD=['kitti/09','kitti/10','kitti/05']
INDOOR=['7scenes/'+s for s in ('office','stairs','redkitchen','fire','pumpkin')]
OLD=ROAD+INDOOR
BASELINES=['native','fast_region.native','uniform_budget.w448','uniform_budget.w416','fast_region.uniform_384']


def save(path,data):
    with NamedTemporaryFile(mode='w',dir=path.parent,delete=False) as f:
        f.write(data)
    Path(f.name).replace(path)


def main():
    fresh=list(report.read(OFFICIAL/'clips.json'))
    roadconfirm=['kitti/00','kitti/02','kitti/07','kitti/08']
    report.CLIPS.update(dict.fromkeys(roadconfirm,'internal_road'))
    report.CLIPS.update({seq:'region_new' for seq in [ROAD[-1],*INDOOR[-2:]]})
    report.CLIPS.update(dict.fromkeys(fresh,'internal_official'))
    policies=list(dict.fromkeys(BASELINES+sorted({p.name.rsplit('.',2)[0] for p in OUT.glob('*.status')})))
    store=OUT/'metrics.json'
    data=report.read(store) if store.exists() else {}
    lines=['# LingBot-Map v2 内部计算实验','',
           'RTX PRO 6000 Blackwell，单卡逐个策略运行。每段用 64 帧建立状态，连续测量后 256 帧，逐帧输出神经位姿及稠密深度。FPS 以总帧数除以同步推理总时长计算；含读图 FPS 加上解码、预处理和上传。统计不含结果落盘。','',
           '位姿按整段 Sim(3) 对齐，ATE 为米。各方法用相同关键帧集合估自己的深度尺度。7Scenes 的普通帧 AbsRel 为百分数，点云 F1 的距离阈值为 5 cm，在 64 个时刻每帧 36×64 个射线上评测。点云和位姿均按片段等权汇总。']
    def get(seq,policy):
        path=report.RAW/report.CLIPS[seq]/policy/seq
        if not (path/'meta.json').exists() or not (path.parent.parent.parent/'native'/seq/'meta.json').exists():return None
        key=policy+'/'+seq
        stamp=(path/'meta.json').stat().st_mtime_ns
        if key not in data or data[key]['stamp']!=stamp:
            v,err=report.collect(seq,policy,True)
            if err:raise ValueError(str((key,err)))
            data[key]=dict(stamp=stamp,v=v)
        return data[key]['v']
    def fmt(x,d=2):
        return '—' if x is None else f'{x:.{d}f}'
    for name,scenes,base in [('原有 3 段 KITTI 和 5 段 7Scenes',OLD,REFERENCE_ROOT),('新增 4 段 7Scenes 官方测试轨迹',fresh,OFFICIAL),('新增 4 段 KITTI 道路轨迹',roadconfirm,REFERENCE_ROOT)]:
        if scenes==roadconfirm and not (report.RAW/'internal_road/native').exists():continue
        report.BASE=base
        lines+=['','## '+name,'']
        rows=[]
        for policy in policies:
            items=[get(seq,policy) for seq in scenes]
            if any(v is None for v in items):continue
            indoor=[v for s,v in zip(scenes,items) if s.startswith('7scenes')]
            road=[v for s,v in zip(scenes,items) if s.startswith('kitti')]
            rate=lambda index:1/np.mean([1/v[index] for v in items])
            av=lambda a,i:np.mean([v[i] for v in a]) if a else None
            mem=av(items,7) if all(v[7] is not None for v in items) else None
            rows.append([policy,fmt(rate(4)),fmt(rate(5)),fmt(av(road,0),3),fmt(av(road,1),3),
                         fmt(av(indoor,0),4),fmt(av(indoor,2),3),fmt(av(indoor,3)),fmt(mem)])
        report.table(lines,['方法','推理 FPS','含读图 FPS','KITTI ATE','KITTI 旋转 RPE °','室内 ATE','室内 AbsRel %','室内 F1 %','峰值显存 GiB 均值'],rows)
        pairs=[('ray_aperture.moment_384','fast_region.uniform_384'),
               ('ray_aperture.blend_384','fast_region.uniform_384'),
               ('ray_aperture.adaptive_384','ray_aperture.blend_384'),
               ('bootstrap.response_384','bootstrap.pooled_384'),
               ('bootstrap.response_384','bootstrap.shuffle_384'),
               ('anchor_shortcut.response_first_384','differential.temporal_first_384'),
               ('anchor_shortcut.response_first_384','fast_region.uniform_384'),
               ('temporal_secant.adapt_first_384','temporal_secant.wrong_first_384'),
               ('temporal_secant.adapt_first_384','temporal_secant.zero_first_384'),
               ('temporal_secant.adapt_first_384','differential.temporal_first_384'),
               ('differential.temporal_first_384','fast_region.uniform_384'),
               ('surface_transition.warp_two_448','surface_transition.identity_two_448'),
               ('surface_transition.warp_two_448','differential.temporal_two_448'),
               ('bootstrap.response_384','fast_region.uniform_384'),
               ('full_anchor_pages.full_384','fast_region.uniform_384'),
               ('full_anchor_pages.balanced_384','full_anchor_pages.full_384'),
               ('future_values.response_035_384','future_values.token_035_384'),
               ('future_values.response_035_384','fast_region.uniform_384'),
               ('differential.temporal_first_512','differential.absolute_first_512'),
               ('differential.temporal_first_512','differential.static_first_512'),
               ('differential.temporal_first_512','plain_gap.first_512'),
               ('differential.role_all_448','differential.temporal_all_448'),
               ('differential.role_all_448','uniform_budget.w448')]
        paired=[]
        for method,control in pairs:
            a=[get(seq,method) for seq in scenes]
            b=[get(seq,control) for seq in scenes]
            if None in a or None in b:continue
            rate=lambda items:1/np.mean([1/v[4] for v in items])
            indoor=[(x,y) for seq,x,y in zip(scenes,a,b) if seq.startswith('7scenes')]
            road=[(x,y) for seq,x,y in zip(scenes,a,b) if seq.startswith('kitti')]
            diff=lambda vals,i,scale=1:scale*np.mean([x[i]-y[i] for x,y in vals]) if vals else None
            paired.append([method,control,f'{rate(a)/rate(b):.3f}×',fmt(diff(road,0),3),
                           fmt(diff(indoor,0,100),2),fmt(diff(indoor,2),2),fmt(diff(indoor,3),2),
                           f'{sum(x[3]>y[3] for x,y in indoor)}/{len(indoor)}' if indoor else '—'])
        if paired:
            lines+=['### 同输入下的增量','',
                    '误差及 F1 列均为候选减去对照。偏差方向和每个片段的胜负同时展示。']
            report.table(lines,['候选','对照','推理速度比','KITTI ATE 差 m','室内 ATE 差 cm',
                                'AbsRel 差 pp','F1 差 pp','F1 提高片段'],paired)
        startup=[]
        for method in policies:
            paths=[report.RAW/report.CLIPS[seq]/method/seq/'meta.json' for seq in scenes]
            if not all(p.exists() for p in paths):continue
            metas=[report.read(p) for p in paths]
            if not all('all_320_fps' in m for m in metas):continue
            startup.append([method,fmt(np.mean([m['prefix_inference_seconds'] for m in metas]),3),
                            fmt(np.mean([m['prefix_peak_allocated_gib'] for m in metas])),
                            fmt(1/np.mean([1/m['all_320_fps'] for m in metas])),
                            fmt(1/np.mean([1/m['all_320_with_io_fps'] for m in metas]))])
        if startup:
            lines+=['### 首次建图和 320 帧平均速度','',
                    '从已加载且预编译的模型开始，包含首八帧联合初始化。显存取框架实际分配峰值。']
            report.table(lines,['方法','前 8 帧合计秒','前 8 帧峰值 GiB','320 帧推理 FPS','320 帧含读图 FPS'],startup)
        if scenes==fresh:
            for seq in scenes:
                rows=[]
                for method in policies:
                    v=get(seq,method)
                    if v is not None:rows.append([method,*[fmt(v[j],4 if j==0 else 2) for j in (0,2,3,4,5)]])
                lines+=['### '+seq,'']
                report.table(lines,['方法','ATE','AbsRel %','F1 %','FPS','含读图 FPS'],rows)
    save(store,json.dumps(data,indent=2,allow_nan=False)+'\n')
    save(OUT/'results.md','\n'.join(lines)+'\n')
    print(OUT/'results.md',flush=True)


if __name__=='__main__':main()
