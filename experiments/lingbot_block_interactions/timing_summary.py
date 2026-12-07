"""Pooled synchronized FPS with two complete-order timing passes and per-scene spread."""
import csv
import json
import tempfile
from collections import defaultdict
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parents[2]/'outputs/lingbot_block_interactions'
def summarize():
    runs=defaultdict(dict)
    for file in sorted((OUT/'timing').glob('*/*/rep*.npz')):
        scene='/'.join(file.parts[-3:-1])
        with np.load(file) as z:
            ids=z['ids'];arms=z['arms'].tolist();s=z['seconds'];keys=z['keys']
        assert s.shape==(len(ids),len(arms)) and np.isfinite(s).all() and (s>0).all()
        assert np.array_equal(np.diff(ids),np.ones(len(ids)-1)) and keys.any() and (~keys).any()
        k=int(file.stem.removeprefix('rep'))
        runs[scene][k]=(ids,arms,s,keys)
    if not runs:return
    table=[]
    def aggregate(label,pairs):
        for k in (0,1):
            if not all(k in v for v in pairs):continue
            orig=[v[k] for v in pairs]
            labels=orig[0][1]
            assert all(labels==v[1] for v in orig)
            for role in ('all','ordinary','key'):
                batches=[s if role=='all' else s[keys if role=='key' else ~keys] for ids,_arms,s,keys in orig]
                z=np.concatenate(batches);means=z.mean(0)
                for i,a in enumerate(labels):
                    table.append(dict(scene=label,rep=k,role=role,arm=a,frames=len(z),
                                      avg_ms=1000*means[i],fps=1/means[i],speedup_vs_native=means[labels.index('native')]/means[i]))
        if not all(all(k in v for k in (0,1)) for v in pairs):return
        for role in ('all','ordinary','key'):
            rr=[e for e in table if e['scene']==label and e['role']==role and e['rep'] in (0,1)]
            for arm in sorted({r['arm'] for r in rr}):
                r=[e for e in rr if e['arm']==arm];native=[e for e in rr if e['arm']=='native']
                assert len(r)==len(native)==2 and len({v['frames'] for v in r})==1
                ms=np.mean([e['avg_ms'] for e in r]);base=np.mean([e['avg_ms'] for e in native]);q=r[0]
                table.append(dict(scene=label,rep='both',role=role,arm=arm,frames=q['frames']*2,avg_ms=ms,fps=1000/ms,speedup_vs_native=base/ms))
    for scene,pair in runs.items():aggregate(scene,[pair])
    aggregate('pooled',list(runs.values()))
    with tempfile.NamedTemporaryFile('w',dir=OUT,delete=False) as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    Path(f.name).replace(OUT/'timing_summary.csv')
    word=['# 同口径原生模型推理计时','',
          '单卡、512×288、两次相反方案顺序。在每个片段里，每个方案独立处理64个未计时热身输入和96个连续实测输入。所有普通帧使用该方案从编码器起的完整前向，关键帧完整提交。GPU同步墙钟计时，含深度、置信度、位姿输出至GPU。已准备输入的磁盘读取、CPU预处理、输出快照和一致性校验在计时区间外。FPS按总帧数除以总时间，包含全部关键帧。','',
          '| 方案 | 汇总 FPS | 平均 ms | 原版相对加速 | 两轮FPS |','|---|---:|---:|---:|---:|']
    for row in table:
        if (row['scene'],row['rep'],row['role']) != ('pooled','both','all'):continue
        r=[e for e in table if e['scene']=='pooled' and e['rep'] in (0,1) and e['role']=='all' and e['arm']==row['arm']]
        word.append(f"| {row['arm']} | {row['fps']:.2f} | {row['avg_ms']:.3f} | {row['speedup_vs_native']:.3f}× | {r[0]['fps']:.2f}, {r[1]['fps']:.2f} |")
    (OUT/'timing_report.md').write_text('\n'.join(word)+'\n')
    print('scenes',len(runs),'complete',sum(len(v)==2 for v in runs.values()))
if __name__=='__main__':summarize()
