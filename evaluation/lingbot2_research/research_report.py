"""Render an always-readable experiment snapshot from completed, paired artifacts."""
from collections import defaultdict
import json
from pathlib import Path
import time
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/lingbot2_research'
BASE=ROOT/'evaluation/lingbot2_vs_abot_20261130/results'
TOTALS={'kitti':11,'vbr':7,'7scenes':7}
def get(path):return json.loads(path.read_text())
def render():
    lines=['# LingBot-Map v2 免训练加速验证','',
           '每个数字来自完整序列。FPS 为输入已在 GPU 上、含相机头与深度头的全部同步前向帧数除以耗时。显存沿用第 65 至 512 帧峰值 allocated GiB。切片、深度与轨迹均沿用原评测协议。','',
           '候选在关键帧用完整历史更新持久状态，只读帧可以更便宜地查询。读写切换时，用关键帧两侧已到达的只读观测估算低精度视角下的锚点位姿，以统一只读输出坐标。关键帧到达时立即输出完整位姿，后续帧无需重算或回改。首尾或缺少两侧观测时沿用原输出。','']
    if (OUT/'freeze.json').exists():
        freeze=get(OUT/'freeze.json');lines+=['冻结结果：'+freeze['status']+' '+freeze.get('policy',''),'']
    else:lines+=['选型进行中。开发序列为 KITTI 09 和 7Scenes office。全量评测含共享开发序列，分析泛化时需单列其余序列。','']
    from role_latency import analyze
    analyze()
    grouped=defaultdict(list)
    rows=[]
    for path in sorted(OUT.glob('r*/*/*/*/metrics.json')):
        folder=path.parent
        rep,policy,dataset,scene=folder.relative_to(OUT).parts
        ref=OUT/rep/'native'/dataset/scene
        if not (ref/'metrics.json').exists(): ref=OUT/'r1/native'/dataset/scene
        historical=False
        if not (ref/'metrics.json').exists():
            ref=BASE/dataset/scene/'lingbot2';historical=True
        p=get(path); b=get(ref/'metrics.json')
        mt=np.load(folder/'forward_seconds.npy');bt=np.load(ref/'forward_seconds.npy')
        assert len(mt)==len(bt) and p['frames']==len(mt)
        assert get(folder/'inference.json')['frame_list_sha256']==get(ref/'inference.json')['frame_list_sha256']
        fps=len(mt)/mt.sum();bfps=len(bt)/bt.sum()
        e=p['pose'];n=b['pose'];f=p.get('dense',{}).get('geometry_sim3_icp',{}).get('f1_05_percent')
        bf=b.get('dense',{}).get('geometry_sim3_icp',{}).get('f1_05_percent')
        mem=get(folder/'efficiency.json')['peak_allocated_gib']
        rows.append(f"|{rep}/{policy}|{dataset}/{scene}|{fps:.2f}|{bfps:.2f}|{100*(fps/bfps-1):+.1f}%|{e['ate_m']:.4f}/{n['ate_m']:.4f}|{e['rpe_translation_m']:.4f}/{n['rpe_translation_m']:.4f}|{e['rpe_rotation_deg']:.4f}/{n['rpe_rotation_deg']:.4f}|{(f'{f:.2f}/{bf:.2f}' if f is not None else '—')}|{mem:.2f}|{'历史' if historical else '本轮'}|")
        grouped[(rep,policy,dataset)].append((e['ate_m'],n['ate_m'],len(mt),mt.sum(),bt.sum(),e['rpe_translation_m'],n['rpe_translation_m'],e['rpe_rotation_deg'],n['rpe_rotation_deg'],historical))
    lines+=['## 完整数据集','', '| 策略 | 数据集 | 序列数 | ATE m 方法/原版 | 平移RPE m 方法/原版 | 旋转RPE ° 方法/原版 | 吞吐提升 | 本轮配对测速序列数 |','|---|---|---:|---:|---:|---:|---:|---:|']
    complete=0
    for (rep,policy,ds),vals in grouped.items():
        if len(vals)!=TOTALS[ds] or policy=='native':continue
        m=np.mean(vals,axis=0)
        lines.append(f'|{rep}/{policy}|{ds}|{len(vals)}|{m[0]:.4f}/{m[1]:.4f}|{m[5]:.4f}/{m[6]:.4f}|{m[7]:.4f}/{m[8]:.4f}|{100*(m[4]/m[3]-1):+.1f}%|{sum(not v[-1] for v in vals)}|')
        complete+=1
    if not complete:lines+=['','尚无完整数据集结果。']
    lines+=['','## 已完成的单序列','', '| 轮次/方法 | 序列 | FPS | 原版 FPS | 变化 | ATE m 方法/原版 | 平移RPE m 方法/原版 | 旋转RPE ° 方法/原版 | 点云F1@5cm % 方法/原版 | 显存 GiB | 原版来源 |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|',*rows,
            '','数据来自 r*/策略/数据集/序列 目录。每条包含完整位姿、逐帧耗时、误差与指标。7Scenes 的 F1 使用相同 Sim(3)+ICP，另存轨迹对齐的点云指标。']
    tmp=OUT/'research_snapshot.tmp';tmp.write_text('\n'.join(lines)+'\n');tmp.replace(OUT/'research_snapshot.md')

if __name__=='__main__':
    if '--monitor' not in sys.argv:render()
    else:
        while True:
            render()
            done=all((OUT/(mode+'_status.json')).exists() and get(OUT/(mode+'_status.json')).get('status')=='queue_complete' for mode in ('cpu','gpu'))
            if done and (OUT/'freeze.json').exists():break
            time.sleep(30)
