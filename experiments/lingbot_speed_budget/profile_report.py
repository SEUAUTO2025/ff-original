"""Write the paired component measurement, with instrumented and clean runs identified."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/lingbot_speed_budget/profile'
CASES = ('kitti/00','7scenes/chess_seq-03')
NAMES = ('视觉编码器','帧内块','全局 QKV 投影与位置编码','全局注意力核（历史及当前帧）','K/V 写入',
         '全局输出投影与 MLP','相机头','深度头','普通帧复用映射','其余')
PARTS = ('encoder','frame_blocks','global_prepare','global_attention','global_kv_write',
         'global_finish','camera_head','depth_head','temporal_reuse','other')


def write_report():
    data = json.loads((OUT/'summary.json').read_text())
    out = ['# LingBot v2 原生分辨率耗时', '',
           'RTX PRO 6000 Blackwell，512×288，编译与缓存实现相同。两个留出片段各从独立的 64 帧预热开始，再连续计 96 帧。按各完整序列长度生成 Uniform320 的关键帧索引。模型每帧输出原生位姿、深度与置信度。',
           '', '## 无插桩逐帧推理', '',
           '| 片段 | 普通帧 / 关键帧 | 原版普通帧 ms | 复用普通帧 ms | 原版关键帧 ms | 复用关键帧 ms | 原版 FPS | 复用 FPS | 加速 |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for scene in CASES:
        native=data[scene+' native']
        current=data[scene+' current']
        n,c=native['all']['wall_ms'],current['all']['wall_ms']
        out.append(f"| {scene} | {native['read']['count']} / {native['key']['count']} | {native['read']['wall_ms']:.2f} | {current['read']['wall_ms']:.2f} | {native['key']['wall_ms']:.2f} | {current['key']['wall_ms']:.2f} | {1000/n:.2f} | {1000/c:.2f} | {n/c:.3f}× |")
    out.extend(['', '## 普通帧 CUDA 耗时', '',
                '另一次运行给组件加 CUDA 事件，统计互斥区间的每帧平均耗时。FPS 取上表无插桩运行。CUDA 事件会引入测量开销，下表单独列总时长。',
                '', '| 组件（ms/普通帧） | KITTI 原版 | KITTI 复用 | 7Scenes 原版 | 7Scenes 复用 |',
                '| --- | ---: | ---: | ---: | ---: |'])
    rows=[data[scene+' '+policy]['read'] for scene in CASES for policy in ('native','current')]
    for label,part in zip(NAMES,PARTS):
        out.append('| '+label+' | '+' | '.join(f"{d['parts_ms'][part]:.2f}" for d in rows)+' |')
    for label,part in [('插桩 GPU 总时间','profiled_cuda_ms'),('无插桩总时间（同步计时）','wall_ms'),('平均已提交的历史帧','mean_previous_commits')]:
        out.append('| '+label+' | '+' | '.join(f'{d[part]:.2f}' for d in rows)+' |')
    out.extend(['', '相机头与深度头包含原模型的全部计算。全局注意力核包含当前帧以及已提交历史，压缩历史只能减少其中一部分时间。原始逐帧耗时及关键帧明细见同目录 JSON。'])
    (OUT/'report.md').write_text('\n'.join(out)+'\n')


if __name__=='__main__':
    write_report()
