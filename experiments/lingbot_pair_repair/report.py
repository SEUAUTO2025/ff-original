"""Build the pilot report from scored live runs, training history and timing records."""
import csv
import json
from pathlib import Path

import numpy as np
from score import OUT, SCENES, ARCHIVE


def read_json(path):
    return json.loads(path.read_text())


def main():
    report = read_json(OUT/'live_scores.json')
    training = read_json(OUT/'training.json')
    methods = tuple(m for m in ('full','matching','previous','single','pair_self','pair','pair_memory','key4') if m in report['macro'])
    all_rows = []
    for scene, rows in report['per_scene'].items():
        for method in methods:
            all_rows.append(dict(clip=scene, method=method, **rows[method]))
    with (OUT/'per_clip.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in all_rows for k in r)))
        writer.writeheader()
        writer.writerows(all_rows)

    macro = report['macro']
    lines = ['# LingBot 普通帧双视图补算实验', '',
             '在 7Scenes 三个独立房间训练，另用 Stairs 选择权重。用 Pumpkin、Fire 和 Chess 各一条短片段评价。每段前 16 帧预热，随后连续 80 帧评分。保持输出位姿来自冻结的追踪器。', '',
             '| 策略 | FPS ↑ | P95 ms ↓ | 新面深度 5 cm 命中率 % ↑ | 同帧新面 F1 % ↑ | 融合新面 F1 % ↑ | 融合全图 F1 % ↑ | ATE cm ↓ | 旋转 RPE ° ↓ |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    fields = ['fps','p95_ms','new_hit','new_f1','fused_new_f1','fused_all_f1','ate_cm','rotation_rpe_deg']
    for m in methods:
        lines.append('| '+m+' | '+' | '.join(f'{macro[m][k]:.3f}' for k in fields)+' |')
    lines.extend(['', '各房间等权。FPS 采用各次实测吞吐的中位数，再按房间等权。速度含跟踪、补算、缓存和同步，输入 RGB 已在设备上，不含读盘、预处理、结果落盘与预热。Pumpkin 首次运行触发即时编译，保留原始 r0 日志，替换为预热后的 r1/r2 作为稳态计时。另两段采用 r0/r1。原版全帧独立预热后采用 r0/r1。各房间先计算 P95 再取平均。新面深度分母是原 key8 普通帧上全部 GT 新表面射线，缺少有效预测算作未命中。融合采用共享预热尺度、方法预测位姿和 2 cm 体素。', '',
                  '| 片段 | 单帧命中 % | 双帧命中 % | 双帧同图对照 % | 单帧→双帧新增命中 / 丢失命中 | 缓存补点命中 / 覆盖的新面射线 | 双帧 / 加缓存查询数 |',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    for scene in SCENES:
        r = report['per_scene'][scene]; paired = report['paired'][scene]
        gt = np.load(ARCHIVE/'geometry'/(scene+'.npz'))
        with np.load(OUT/'live'/scene/'pair_memory.npz') as mem, np.load(OUT/'live'/scene/'pair.npz') as pair:
            select = mem['memory'] & ~gt['key'][:,None,None] & (gt['mask']==2)
            passed = abs(mem['z']*r['pair_memory']['scale']-gt['depth']) <= .05
            cache_count = int(select.sum())
            cache_hits = int((select & passed).sum())
            queries = [int(a['roi'].reshape(len(a['ids']),-1).any(1).sum()) for a in [pair,mem]]
        lines.append(f"| {scene} | {r['single']['new_hit']:.2f} | {r['pair']['new_hit']:.2f} | {r['pair_self']['new_hit']:.2f} | {paired['gained']} / {paired['lost']} | {cache_hits} / {cache_count} | {queries[0]} / {queries[1]} |")
    lines.extend(['', 'single 与 pair 用相同参数量、训练样本和优化步数。pair_self 原样运行 pair 权重，将旧图换为当前图并使用单位相对位姿，检验对应关系提供的信息。previous 投影上一普通帧的廉价深度。pair_memory 将置信度至少 0.5 的局部点保留到近期缓存，再作遮挡与颜色检查。', '',
                  f"训练 {training['train_samples']} 例，验证 {training['val_samples']} 例，每臂 {training['args']['steps']} 步。按验证房间缺口 log 深度 MAE 选出的步数为 single {training['best_steps']['single']}，pair {training['best_steps']['pair']}。训练先验由已有 LingBot 的历史深度与估计位姿重投影模拟，在线评测直接使用 PnP 跟踪器的观测。", '',
                  '[评测协议](protocol.json) · [逐片段结果](per_clip.csv) · [原始评分](live_scores.json) · [训练记录](training.json)'])
    dp = read_json(OUT/'live_parallax.json')
    lines.extend(['', '在三个测试房间中，用估计相机位姿把同一批修补新面射线的 GT 深度增加 5 cm，测它们在上一帧图像中的位移。两种深度假设均落在上一帧画内时，各房间的中位位移依次为 '+
                  '、'.join(f"{dp[s]['median_px']:.3f} px" for s in SCENES)+'（Pumpkin、Fire、Chess）。这是离线灵敏度诊断，未参与训练或路由。',
                  "实测覆盖三个室内短片段。", '',
                  '[视差敏感性](live_parallax.json) · [同图验证](validation_self.json)'])
    if 'full' in macro:
        lines.extend(['', '| 区域诊断 | 原窗口内改用原版深度后的新面 5 cm 命中 % | 原窗口内理想全对 % | 双帧与同图预测深度差的中位数（mm） |', '|---|---:|---:|---:|'])
        for scene in SCENES:
            folder = OUT/'live'/scene
            gt = np.load(ARCHIVE/'geometry'/(scene+'.npz'))
            with np.load(folder/'pair.npz') as pp, np.load(folder/'full.npz') as full, np.load(folder/'matching.npz') as match, np.load(folder/'pair_self.npz') as self_pair:
                scale = report['per_scene'][scene]['full']['scale']
                selected = (gt['mask']==2) & ~gt['key'][:,None,None]
                rr = pp['repair']
                base_hits = (np.abs(scale*match['z']-gt['depth']) <= .05) & (match['conf']>0)
                full_hits = (np.abs(scale*full['z']-gt['depth']) <= .05) & (full['conf']>0)
                replacement = np.where(rr,full_hits,base_hits)
                ideal = np.where(rr,True,base_hits)
                delta = np.abs(scale*(self_pair['z']-pp['z']))[rr & selected]
                lines.append(f"| {scene} | {100*replacement[selected].mean():.2f} | {100*ideal[selected].mean():.2f} | {1000*np.median(delta):.2f} |")
        lines.extend(['', '区域诊断只改写在线模型实际填补的像素，其余像素沿用匹配结果；完整模型输出替换与理想全对均为离线参照。'])
    delta = macro['pair']['new_hit']-macro['single']['new_hit']
    memory_delta = macro['pair_memory']['new_hit']-macro['key4']['new_hit']
    lines[2:2] = [f"按房间等权，双帧补算相较单帧的新面 5 cm 命中率差值为 {delta:+.2f} 个百分点。双帧加缓存对 Key4 的同一指标差值为 {memory_delta:+.2f} 个百分点。", '']
    lines.extend(['', '复现入口：从工作区根目录运行以下命令。固定划分和训练设定见 data/manifest.json 与 training.json。', '',
                  '```bash',
                  'PY=/root/autodl-tmp/env/lingbot-map2/bin/python',
                  'DIR=experiments/lingbot_pair_repair',
                  'OPENBLAS_NUM_THREADS=1 "$PY" "$DIR/data.py" --prepare',
                  'OPENBLAS_NUM_THREADS=1 "$PY" "$DIR/train.py" --workers 3',
                  'bash "$DIR/run_live.sh" --modes full matching key4 previous single pair pair_self pair_memory',
                  'bash "$DIR/run_live.sh" --scenes pumpkin_seq-07 --rep-start 2 --reps 1',
                  'OPENBLAS_NUM_THREADS=1 "$PY" "$DIR/score.py" archive',
                  'OPENBLAS_NUM_THREADS=1 "$PY" "$DIR/score.py" live',
                  'OPENBLAS_NUM_THREADS=1 "$PY" "$DIR/parallax.py" --live',
                  'OPENBLAS_NUM_THREADS=1 "$PY" "$DIR/report.py"',
                  '```'])
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
