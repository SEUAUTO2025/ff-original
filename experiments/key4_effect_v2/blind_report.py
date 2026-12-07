"""Render the direct four-way, closed-loop held-out benchmark."""
import csv
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/key4_effect_v2/blind_timing'
POLICIES = ('fixed','age4','v1','v2')


def render():
    office = OUT/'office_gt.json'
    subprocess.run([str(ROOT/'env/abot-recon/bin/python'),str(Path(__file__).with_name('blind_office_gt.py'))],check=True)
    depth = json.loads(office.read_text())
    rows, display, depths = [], [], []
    for stem in ('kitti-08','7scenes-office','vbr-colosseo_train0_processed_aligned'):
        d = json.loads((OUT/(stem+'_511.json')).read_text())
        for p in POLICIES:
            s = d['summary'][p]
            r = next(r for r in d['runs'] if r['policy'] == p)
            row = dict(dataset=d['dataset'],scene=d['scene'],start=d['start'],frames=d['length'],policy=p,
                       **s,ratio_vs_age4=s['fps']/d['summary']['age4']['fps'],ratio_vs_v1=s['fps']/d['summary']['v1']['fps'],
                       match_failure=r['failed'],native_excl_warmup=r['native_timed'],extra_paid=r['paid'])
            if d['scene'] == 'office':
                row.update(depth_gt_absrel_pct=depth[p]['depth_gt_absrel_pct'], f1_05_percent=depth[p]['f1_05_percent'],
                           f1_25_percent=depth[p]['f1_25_percent'])
                depths.append(f"| {p} | {row['depth_gt_absrel_pct']:.2f} | {row['f1_05_percent']:.2f} | {row['f1_25_percent']:.2f} |")
            rows.append(row)
            display.append(f"| {d['scene']} | {p} | {s['fps']:.2f} | {s['ratio_vs_fixed']:.3f} | {s['p95_ms']:.2f} | {s['native']} | {s['ate']:.4f} | {s['rpe_rotation_deg']:.3f} | {s['depth_pct']:.2f} |")
    with (OUT/'metrics.csv').open('w') as fp:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(fp,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    aggregates = []
    for p in POLICIES:
        group = [r for r in rows if r['policy'] == p]
        times = [(r['frames']-1)/r['fps'] for r in group]
        pooled = sum(r['frames']-1 for r in group)/sum(times)
        full = sum(r['native'] for r in group)
        relative = sum(r['ate']/next(x['ate'] for x in rows if x['scene']==r['scene'] and x['policy']=='fixed') for r in group)/len(group)
        aggregates.append(f"| {p} | {pooled:.2f} | {full} | {relative:.3f} |")
    lines = ['# 留出片段上的四组单卡实测', '',
             'KITTI 08、7Scenes Office、VBR Colosseo 分别使用第 511 至 606 帧（从 0 编号）。每段的 96 帧此前均未用于训练或选参。原始 Uniform320 写入计划基于完整序列长度，沿用真实的历史前缀。每个策略运行两遍，各场景轮换起始顺序，并倒序复测。速度合并两遍的耗时，排除相同的首帧。计时包含开关、缩略图、匹配及失败后的完整前向，起点为原始图已解码且模型输入已在 GPU 上。', '',
             'fixed 是原始 Key4 固定周期，v1 与 v2 是评测前已冻结的学习开关。根据此前三个片段的观察，额外加入无需训练的 age4 对照。每次历史写入及匹配失败都会更新 age4 的参考帧，离上次参考帧四帧时完整推理。', '',
             '| 片段 | 策略 | FPS ↑ | 相对 fixed | P95 ms ↓ | 完整前向/96 ↓ | ATE m ↓ | 旋转 RPE ° ↓ | 深度相对原版偏差 % ↓ |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|', *display, '',
             '位姿均对同一段真值计算，四个策略共享原模型在该片段拟合的 Sim(3)。最后一列逐帧比较输出深度与同帧完整 LingBot 前向。', '',
             '| 策略 | 三段合并 FPS ↑ | 完整前向/288 ↓ | 片段 ATE 相对 fixed（等权）↓ |', '|---|---:|---:|---:|', *aggregates, '',
             '## Office 的 RGB-D 真值', '',
             f"每五帧取一帧，共 {len(depth['frame_ids'])} 帧，使用 {depth['valid_rgbd_pixels']} 个有真值深度的采样点。深度使用同一整体尺度，点云先几何 Sim(3) 对齐再做 ICP。这里只统计该片段上的稀疏采样。", '',
             '| 策略 | 深度 AbsRel % ↓ | 点云 F1@5cm % ↑ | 点云 F1@25cm % ↑ |', '|---|---:|---:|---:|', *depths, '']
    (OUT/'report.md').write_text('\n'.join(lines))
    print('wrote', OUT/'metrics.csv', OUT/'office_gt.json', OUT/'report.md', flush=True)

if __name__ == '__main__':
    render()
