"""Audit synchronized timings and serialized predictions across engineering controls, on CPU."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'outputs/lingbot2_target_speed'
REPORT = ROOT / 'outputs/lingbot2_neural_regions/engineering_repeats.md'
METHODS = {
    '原版512': 'native',
    '融合512': 'fast_region.native',
    '均匀384': 'grid.uniform_384',
    '融合384': 'fast_region.uniform_384',
    '固定两块': 'fast_region.fixedlinear2short_384',
    '选区两块': 'fast_region.policylinear2short_384',
}
ARCHIVE = {
    'kitti/09': 'paired1', '7scenes/office': 'paired1',
    'kitti/10': 'heldout1', '7scenes/stairs': 'heldout1',
    '7scenes/redkitchen': 'kitchen1',
    'kitti/05': 'region_new', '7scenes/fire': 'region_new', '7scenes/pumpkin': 'region_new',
}
PAIRS = [('原版512', '融合512'), ('原版512', '均匀384'), ('均匀384', '融合384'),
         ('原版512', '融合384'), ('融合512', '融合384'), ('融合384', '选区两块'),
         ('固定两块', '选区两块')]
PROTOCOL = 'collect_before_stream_v1'


def table(lines, head, rows):
    lines.append('| ' + ' | '.join(head) + ' |')
    lines.append('|' + '|'.join('---' for _ in head) + '|')
    lines.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)
    lines.append('')


def read_run(split, seq, method):
    folder = RAW / split / METHODS[method] / seq
    if not (folder / 'meta.json').exists():
        return None
    meta = json.loads((folder / 'meta.json').read_text())
    if (meta['sequence'], meta['policy']) != (seq, METHODS[method]):
        raise ValueError('归档标签不符')
    ids = np.asarray(meta['raw_ids'])
    if ids.size != 256 or np.any(np.diff(ids) != 1) or meta['frames'] != len(ids):
        raise ValueError('帧数或连续性不符')
    if meta['warmup_start'] != ids[0] - 64:
        raise ValueError('预热帧数不符')
    with np.load(folder / 'timing.npz') as timing:
        infer, io = timing['seconds'], timing['with_io']
    if infer.shape != io.shape or infer.shape != ids.shape or not (np.isfinite(io) & (infer > 0) & (io >= infer)).all():
        raise ValueError('计时字段异常')
    fps, io_fps = len(ids) / infer.sum(), len(ids) / io.sum()
    np.testing.assert_allclose([fps, io_fps], [meta['fps'], meta['with_io_fps']], rtol=1e-6)
    poses = np.load(folder / 'poses.npy')
    if poses.shape != (len(ids), 4, 4) or not np.isfinite(poses).all():
        raise ValueError('位姿无效')
    data = {'pose': poses}
    if seq.startswith('7scenes/'):
        offset = np.arange(len(ids))
        selected = offset % 4 == (offset // 4) % 4
        with np.load(folder / 'depth_samples.npz') as dense:
            np.testing.assert_array_equal(dense['ids'], ids[selected])
            for key, shape in [('depth', (64, 36, 64)), ('confidence', (64, 36, 64)), ('intrinsics', (64, 3, 3))]:
                array = dense[key]
                if array.shape != shape or not np.isfinite(array).all():
                    raise ValueError(f'{key} 形状或数值无效')
                data[key] = array
    return dict(meta=meta, fps=fps, io=io_fps, p95=np.percentile(infer, 95) * 1000, data=data)


def compare(a, b):
    for key in ('sequence', 'raw_ids', 'warmup_start', 'commit_ids'):
        if a['meta'][key] != b['meta'][key]:
            raise ValueError(f'运行输入不匹配，字段 {key}')
    if a['data'].keys() != b['data'].keys():
        raise ValueError('待比较的归档字段不匹配')
    result = {}
    for key, x in a['data'].items():
        y = b['data'][key]
        if x.shape != y.shape:
            raise ValueError(f'{key} 形状不匹配')
        different = np.count_nonzero(x != y)
        result[key] = '相等' if not different else f'{different}/{x.size} · {np.abs(x-y).max():.3g}'
    return result


def protocol(run):
    return run['meta'].get('memory_protocol', '旧')


def render(runs, missing, repeat_names):
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')
    lines = ['# LingBot-Map v2 工程对照与复测', '', f'北京时间 {stamp}。每段预热 64 帧，计时 256 帧。推理和含读图两种吞吐量均用帧数除以逐帧耗时总和，每帧等待 GPU 完成。含读图的计时覆盖解码、预处理与上传，落盘、下载输出和离线评分均在计时之外。', '',
             '原版512对融合512检验原分辨率上的缓存优化。均匀384对融合384检验同一分辨率上的缓存优化。融合384对选区两块检验加入局部计算的代价，固定两块对选区两块检验相同预算下选区的影响。', '',
             '初测包含五个早期片段，另有三个事先选定的片段。复测独立记录 KITTI 09 与 office。下表倍速为同片段右侧方法相对左侧方法的比值，再按片段等权平均。缺一项即留空。', '', '## 分组配对速度', '']
    paired = []
    groups = [('首批', '初测', list(ARCHIVE)[:5]), ('新增', '初测', list(ARCHIVE)[5:])]
    groups.extend((name, name, list(ARCHIVE)[:2]) for name in repeat_names)
    for label, phase, seqs in groups:
        for left, right in PAIRS:
            pairs = [(runs[phase, s, left], runs[phase, s, right]) for s in seqs
                     if (phase,s,left) in runs and (phase,s,right) in runs]
            for a, b in pairs:
                compare(a, b)
            paired.append([label, f'{left} → {right}', f'{len(pairs)}/{len(seqs)}',
                           *[f'{np.mean([b[k]/a[k] for a,b in pairs]):.3f}×' if len(pairs)==len(seqs) else '—'
                             for k in ('fps', 'io')]])
    table(lines, ['片段集合', '对照', '配对覆盖', '推理倍速', '含读图倍速'], paired)
    lines += ['## 各次测量', '',
              '显存单位为 GiB。旧测量没有在每个流创建前回收 Python 循环引用，跨片段可能累积旧缓存，峰值只作为审计记录。带 GC 标记的测量在创建前回收并同步，空闲列给出创建流前的已分配显存。峰值只统计 PyTorch 已分配内存。', '']
    measurements = []
    for (phase, seq, name), run in runs.items():
        meta=run['meta']
        idle=meta.get('pre_stream_allocated_gib')
        measurements.append([phase, seq, name, f"{run['fps']:.2f}", f"{run['io']:.2f}", f"{run['p95']:.2f}",
                             'GC' if protocol(run)==PROTOCOL else protocol(run),
                             f'{idle:.2f}' if idle is not None else '—', f"{meta['peak_gib']:.2f}"])
    table(lines,['轮次','片段','方法','推理 FPS','含读图 FPS','推理 P95 ms','显存口径','流前显存','峰值显存'],measurements)
    lines += ['## 已保存输出的逐元素核验', '',
              '位姿包含 256 帧的 4×4 矩阵。室内深度和置信度每段保存 64 帧、每帧 36×64 个像素，内参保存这 64 帧的 3×3 矩阵。相等指全部存档元素逐元素数值相等。出现差异时给出变化元素数/总数和最大绝对差，两块选区对照允许输出发生变化。', '']
    diffrows=[]
    def pair_row(label, seq, desc, a, b):
        diffs=compare(a,b)
        diffrows.append([label,seq,desc,*[diffs.get(k,'—') for k in ('pose','depth','confidence','intrinsics')]])
    for phase in ['初测',*repeat_names]:
        for s in ARCHIVE:
            for left,right in [('原版512','融合512'),('均匀384','融合384'),('融合384','选区两块'),('固定两块','选区两块')]:
                if (phase,s,left) in runs and (phase,s,right) in runs:
                    pair_row(phase,s,left+' → '+right,runs[phase,s,left],runs[phase,s,right])
    for phase in repeat_names:
        for s in ARCHIVE:
            for name in METHODS:
                if ('初测',s,name) in runs and (phase,s,name) in runs:
                    pair_row('初测 → '+phase,s,name,runs['初测',s,name],runs[phase,s,name])
    table(lines,['轮次','片段','对照','位姿','深度','置信度','内参'],diffrows)
    lines += ['## 复测相对初测', '', '同一方法同一片段的两次测速。峰值同时标出源协议，标记“旧”的数值可能有跨流累积。', '']
    rep_rows = []
    for (phase,s,name), b in runs.items():
        if phase=='初测' or ('初测',s,name) not in runs:continue
        a=runs['初测',s,name]
        rep_rows.append([phase,s,name,f"{(b['fps']/a['fps']-1)*100:+.1f}%",f"{(b['io']/a['io']-1)*100:+.1f}%",
                         f"{a['meta']['peak_gib']:.2f} → {b['meta']['peak_gib']:.2f}",
                         ('GC' if protocol(a)==PROTOCOL else protocol(a))+' → '+('GC' if protocol(b)==PROTOCOL else protocol(b))])
    table(lines,['复测轮次','片段','方法','推理 FPS 变化','含读图 FPS 变化','峰值显存 GiB','显存口径'],rep_rows)
    lines += ['## 数据完整性', '', '每轮只读取已经生成的 meta.json，并用逐帧计时数组、测量帧、预热区间和关键帧列表做配对检查。', '']
    lines += ['- '+line for line in missing]
    return '\n'.join(lines).rstrip()+'\n'


def main():
    repeats = sorted(set(['region_repeat1']+[p.name for p in RAW.glob('region_repeat*') if p.is_dir()]))
    runs, missing = {}, []
    for phase in ['初测', *repeats]:
        for seq, archive in ARCHIVE.items():
            if phase!='初测' and seq not in list(ARCHIVE)[:2]:continue
            absent=[]
            for method in METHODS:
                try:
                    result=read_run(archive if phase=='初测' else phase,seq,method)
                except (OSError, EOFError, KeyError, ValueError, AssertionError) as err:
                    missing.append(f'{phase} / {seq} / {method}，归档异常 {type(err).__name__} {str(err).splitlines()[0] if str(err) else ""}')
                    continue
                if result:
                    runs[phase,seq,method]=result
                else:absent.append(method)
            if absent:missing.append(f'{phase} / {seq} 待测或未归档 · '+ '、'.join(absent))
    result=render(runs,missing or ['已取得全部预期归档。'],repeats)
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile('w',dir=REPORT.parent,delete=False) as stream:
        stream.write(result)
        tmp=Path(stream.name)
    tmp.replace(REPORT)
    print(REPORT)


if __name__=='__main__':
    main()
