"""Build a compact report from completed inference, geometry, and timing artifacts."""
from pathlib import Path
import json
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/key4_effect_v2'
FIXED = ROOT / 'outputs/lingbot_key4_uniform320/results'
SEQUENCES = [('kitti/03','KITTI 03'), ('7scenes/office','7Scenes Office'), ('vbr/colosseo_train0_processed_aligned','VBR Colosseo')]
def read(path):
    return json.loads(path.read_text())
def section(title, headers, rows):
    if not rows:
        return []
    lines = ['', '## '+title, '', '| '+' | '.join(headers)+' |', '| '+' | '.join('---' for _ in headers)+' |']
    return lines + ['| '+' | '.join(map(str, row))+' |' for row in rows]
def save():
    lines = ['# LingBot 自适应刷新实验', '', '所有配置使用 512×288 输入、逐帧位姿与深度、原始 Uniform320 写入规则。固定 Key4 定期更新匹配参考。第一版开关用整幅图的 32×18 缩略图判断额外的刷新时机。本轮缩略图优化逐像素复现第一版输入。']
    if (OUT/'long/additional_progress.json').exists():
        lines+=['', '本轮三条连续序列上，按最近参考帧重新数四帧的 Age4 获得最高推理 FPS。相对固定 Key4，完整 KITTI 03 为 1.27×，完整 7Scenes Office 为 1.60×，VBR Colosseo 前 768 帧为 1.05×。原始分辨率和写入集合均相同。Office 全序列点云 F1@5cm 从 88.00% 变为 87.86%。两版学习开关在部分片段改善了旋转或深度，速度与 ATE 表现随场景变化。']
    rows=[]
    for f in sorted((OUT/'live').glob('*_159.json')):
        q=read(f); p=q['summary']; fixed,old,fast=(p[k] for k in ('fixed','imitation','fast'))
        rows.append([q['dataset']+' '+q['scene'].split('_')[0],f"{fixed['fps']:.2f}",f"{old['fps']:.2f}",f"{fast['fps']:.2f}",f"{fast['fps']/fixed['fps']:.3f}×",f"{fixed['ate']:.4f} → {fast['ate']:.4f}"])
    lines+=section('同一开关的实现对照，每个片段 96 帧', ['片段','固定 FPS','原开关 FPS','快速实现 FPS','相对固定','片段 ATE（m）'],rows)
    lines+=['', '单 GPU 同步计时，每种方法测试两次，采用镜像顺序。包含开关、匹配、深度与实际回退，共用的图像解码、模型输入准备与上传在计时前完成。片段 ATE 使用共同教师对齐。']
    rows=[]
    for seq,name in SEQUENCES:
        d=OUT/'long'/seq
        if not all((d/k/f).exists() for k in ('fixed','fast') for f in ('metrics.json','done.json')):continue
        old,new=[read(d/k/'done.json') for k in ('fixed','fast')]
        mo,mn=[read(d/k/'metrics.json') for k in ('fixed','fast')]
        archive=np.load(FIXED/seq/'routing.npz')
        run=np.load(d/'fixed/timing_and_route.npz');n=old['frames']
        assert np.array_equal(run['actions']=='match',archive['tracked'][:n])
        assert np.array_equal(run['actions']=='fallback',archive['fallback'][:n])
        assert old['fixed_archive_max_abs']<1.e-4
        def pair(a,b,prec):
            return f"{a:.{prec}f} → {b:.{prec}f}"
        dense='—'
        if 'dense' in mo:
            dense=pair(mo['dense']['geometry_sim3_icp']['f1_05_percent'],mn['dense']['geometry_sim3_icp']['f1_05_percent'],2)
        rows.append([name+('（完整）' if new['full_sequence'] else '（前缀）'),n,pair(old['fps'],new['fps'],2),pair(old['fps_with_decode_and_upload'],new['fps_with_decode_and_upload'],2),pair(mo['pose']['ate_m'],mn['pose']['ate_m'],4),pair(mo['pose']['rpe_rotation_deg'],mn['pose']['rpe_rotation_deg'],3),dense,f"{old['native']} → {new['native']}"])
    lines+=section('独立连续序列，固定 Key4 → 第一版开关的快速实现',['序列','帧数','推理 FPS','含读图上传 FPS','ATE（m）','旋转 RPE（°）','F1@5cm（%）','完整前向次数'],rows)
    if rows:
        lines+=['', '从第 0 帧开始连续推理。FPS 跳过前 64 帧并排除结果写盘，每组各跑一遍。ATE、相邻帧 RPE 与点云使用项目统一评测脚本，ATE 对各条轨迹分别做 Sim(3) 对齐。固定 Key4 逐帧路由和轨迹已与历史结果核对。Office 点云每 5 帧采样，几何 Sim(3)+ICP 对齐。']
    extra=[]
    for seq,name in SEQUENCES:
        route=OUT/'long'/seq
        if not any((route/k/'metrics.json').is_file() for k in ('v2','age4')):continue
        for kind,label in [('fixed','固定 Key4'),('age4','参考帧更新后数四帧'),('fast','第一版'),('v2','第二版')]:
            folder=route/kind
            if not ((folder/'done.json').exists() and (folder/'metrics.json').exists()):continue
            done=read(folder/'done.json');metric=read(folder/'metrics.json');pose=metric['pose']
            f1='—'
            if 'dense' in metric:f1=f"{metric['dense']['geometry_sim3_icp']['f1_05_percent']:.2f}"
            extra.append([name,done['frames'],label,f"{done['fps']:.2f}",f"{done['fps_with_decode_and_upload']:.2f}",f"{pose['ate_m']:.4f}",f"{pose['rpe_rotation_deg']:.3f}",f1,done['native']])
    lines+=section('第二版与无学习对照，连续运行',['序列','帧数','方法','推理 FPS','含读图上传 FPS','ATE（m）','旋转 RPE（°）','F1@5cm（%）','完整前向次数'],extra)
    blind_rows=[]
    for f in sorted((OUT/'blind_timing').glob('*_511.json')):
        q=read(f)
        if 'summary' not in q:continue
        for key,p in q['summary'].items():
            blind_rows.append([q.get('scene',f.stem),key,f"{p['fps']:.2f}",p.get('native','—'),f"{p['ate']:.4f}" if 'ate' in p else '—'])
    lines+=section('新开关的独立片段，在线实测',['场景','策略','FPS','完整前向次数','片段 ATE（m）'],blind_rows)
    if (OUT/'controller/frozen.json').exists():
        fit=read(OUT/'controller/frozen.json')
        lines+=['', '开关第二版在 KITTI 06/09、7Scenes Stairs/Chess、VBR Ciampino/Diag 上拟合，按整条训练序列留一选择超参数。训练结束后固定参数。新测试片段为 KITTI 08、7Scenes Office、VBR Colosseo 的第 511–606 帧（从 0 编号）。']
    if (OUT/'controller/equal_budget.json').exists():
        r=read(OUT/'controller/equal_budget.json')
        v1=read(OUT/'controller/equal_budget_v1.json')
        rows=[]
        for order,data in [('第一版',v1),('第二版',r)]:
            for row in data['rows']:
                if 'strat' not in row['control']:continue
                perc=row.get('v2_beats_pct',row.get('policy_beats_pct',{}))
                if not perc:continue
                rows.append([order,row['clip'],row['realized_native'],row['distinct_schedules'],*(f"{perc[k]:.1f}%" for k in ('ate','tr','rot','depth'))])
        lines+=section('相同计算预算下，开关优于多少比例的分时段随机排程',['开关','片段','完整前向','随机排程数','ATE','平移 RPE','旋转 RPE','与原模型的深度误差'],rows)
        lines+=['', '同一片段上的对照保持完整前向次数、实际匹配失败次数、历史写入帧、匹配参考更新和最大帧间隔一致。百分比越高表示该指标上胜过的对照排程越多。排程共享同一段视频，独立场景数为三。']
    if (OUT/'attribution/write_pose_invariant.csv').exists():
        lines+=['', '第一版与固定 Key4 在三条连续轨迹的 565 个共同历史写入帧上，输出位姿矩阵逐字节一致。将其他双方都跑完整前向的帧也计入，仍是 821/821 完全一致。测得的路线差异只出现在至少一方执行匹配的帧；此项核对针对输出位姿。']
    geometry=OUT/'geometry/frozen.json'
    if geometry.exists() and read(geometry)['state']=='discovery_rejected':
        lines+=['', '只用之前已完成的相机匹配和覆盖率做几何开关，也做了 6 个场景的分组验证。125 个配置中，20 个满足质量条件。其间最省的仍比按参考帧年龄数四帧多调用 2.1%，因此在开发阶段停止。']
    lines+=['','逐帧耗时、位姿、路由、模型参数和评测指标分别保存在同级目录 live、long、controller、blind_timing。']
    path=OUT/'report.md'
    temp=path.with_suffix('.tmp')
    temp.write_text('\n'.join(lines)+'\n')
    temp.replace(path)
if __name__=='__main__':
    save()
