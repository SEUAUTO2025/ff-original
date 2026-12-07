"""Relative orientation from the last in-window, fully warmed, true commit to an ordinary frame."""
import argparse
import csv
import io
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/lingbot_prune_streaming'
ARCH=ROOT/'outputs/lingbot_prune_correction/stream'
BINS=('1','2-3','4+')
ARCHIVE_ARM={'native':'native','shared':'b08_shared','typed':'b08_typed','context':'b08_context',
             'state_sparse':'b08_state_sparse','state_dense':'b08_state_dense'}


def load_json(path):
    return json.loads(path.read_text())


def atomic(path, data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(data)
    tmp.replace(path)


def paths():
    pairs=[]
    for p in sorted((ARCH/'runs').glob('*/*_0.json')):
        case=int(p.parent.name)
        arm=p.stem[:-2]
        if arm in ARCHIVE_ARM:pairs.append((case,ARCHIVE_ARM[arm],p,p.with_suffix('.poses.npy')))
    for p in sorted((OUT/'results').glob('b*/*.json')):
        if p.stem.isdigit():pairs.append((int(p.stem),p.parent.name,p,p.with_suffix('.poses.npy')))
    return pairs


def case_data(c):
    raw=np.asarray(c['raw_ids'])
    segment=np.arange(c['score_start'],c['score_start']+c['scored_frames'])
    pos=np.searchsorted(raw,segment)
    assert np.array_equal(raw[pos],segment)
    keys=np.asarray(c['submitted_raw_ids'])
    committed=np.isin(segment,keys)
    # If n is the count of commits visible at the arrival, keys[n-1] is
    # the most recent one. Exclude committed arrivals, including the reference itself.
    n=np.searchsorted(keys,segment,side='right')
    last=keys[np.maximum(n-1,0)]
    assert np.all(last[~committed]<segment[~committed])
    mask=~committed & (n>=72) & (last>=segment[0])
    ref=last[mask]-segment[0]
    end=np.flatnonzero(mask)
    age=segment[end]-segment[ref]
    groups=[age==1,(age>=2)&(age<=3),age>=4]
    gt_file=ARCH/'gt'/f"{c['index']:02}_at{c['score_start']}.npz"
    with np.load(gt_file) as data: gt=data['poses']
    return pos, ref, end, age, groups, gt


def relative(rot, ref, end):
    return rot[ref].inv()*rot[end]


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def baseline(arm):
    if arm=='native':return None
    if arm=='b08_shared':return 'native'
    if arm.startswith('b08_'):return 'b08_shared'
    prefix,mode=arm.split('_',1)
    if mode=='base': return 'native'
    if mode in ('last','lag2','edge','edge_shuffle'):return prefix+'_off'
    return prefix+'_base'


def update():
    cases=load_json(OUT/'frozen_windows.json')['cases']
    all_cases={c['index']:c for c in cases}
    pre={i:case_data(c) for i,c in all_cases.items()}
    rows={}
    for i,arm,mark,path in paths():
        if not read_complete(mark) or not path.is_file(): continue
        pos, ref, end, age, groups,gt=pre[i]
        raw=np.load(path)
        assert len(raw)==len(all_cases[i]['raw_ids'])
        p=Rotation.from_matrix(raw[pos,:3,:3])
        g=Rotation.from_matrix(gt[:,:3,:3])
        if len(end):
            truth=relative(g,ref,end)
            estimate=relative(p,ref,end)
            error=np.rad2deg((truth.inv()*estimate).magnitude())
            gt_motion=np.rad2deg(truth.magnitude())
        else:
            error=gt_motion=np.zeros(0)
        c=all_cases[i]
        for label, take in zip(BINS,groups,strict=True):
            n=int(take.sum())
            rows[i,arm,label]=dict(index=i,dataset=c['dataset'],scene=c['scene'],score_start=c['score_start'],
                      arm=arm,age_bin_raw_frames=label,score_frames=c['scored_frames'],ordinary_in_score=c['scored_ordinary'],
                      eligible_ordinary=len(end),ordinary_targets=n,distinct_reference_commits=len(np.unique(ref[take])),
                      age_min=(int(age[take].min()) if n else None),age_max=(int(age[take].max()) if n else None),
                      gt_angle_rms_deg=(rms(gt_motion[take]) if n else None),rotation_rmse_deg=(rms(error[take]) if n else None))
    for (i,arm,age),row in rows.items():
        ref=baseline(arm)
        base=rows.get((i,ref,age),{}).get('rotation_rmse_deg')
        row.update(direct_control=ref,control_rotation_rmse_deg=base,
                   delta_from_control_deg=(row['rotation_rmse_deg']-base if base is not None else None))
    keys=sorted(rows)
    if not keys:return
    data=io.StringIO()
    w=csv.DictWriter(data,list(rows[keys[0]]))
    w.writeheader();w.writerows(rows[k] for k in keys)
    atomic(OUT/'role_or_age.csv',data.getvalue())
    human={'native':'未删层原版','base':'旧共享校正','off':'当前帧静态校正','last':'最近一次提交条件','lag2':'更早一次提交条件',
           'memory':'特殊值写入历史','read':'仅普通帧读特殊值校正','patch':'图像值写入历史',
           'edge':'特征变化配对校准','edge_shuffle':'错开帧配对校准','b08_state_sparse':'8块·稀疏校准','b08_state_dense':'8块·密集校准'}
    lines=['# 相对最近一次提交的旋转误差','',
        '对每个普通帧，取它与最近一次真实提交帧之间的相对旋转，与同一对 GT 相对旋转比较。表中为角度 RMSE（度），越低越好。两端均在同一个连续计分窗口内。引用的提交已累计至少 72 次写入，对应 8 帧初始化和 64 帧局部窗口。间隔按原始输入帧号计。相对旋转不依赖轨迹的全局坐标系和尺度。','',
        '每个场景独立统计。每格上方列出普通目标帧数、不同参考提交数和 GT 转角 RMS。邻近普通帧可共享同一提交，样本相关。分桶还受原提交间隔、运动幅度与场景影响；跨桶误差差异不能单独归因于历史年龄。','',
        '[包含所有 8/12/16 块方案与逐场配对差值的 CSV](role_or_age.csv) · [同窗口整体几何结果](report.md)']
    for i,c in all_cases.items():
        available=sorted(arm for j,arm,b in keys if j==i and b=='1')
        if not available:continue
        native=[rows[i,'native',b] for b in BINS]
        title=c['scene'].split('_')[0] if c['dataset']=='waymo' else c['scene']
        lines+=['',f"## {c['dataset']} {title}",'',
            f"计分 {c['scored_frames']} 帧，其中普通帧 {c['scored_ordinary']} 个，满足历史与 GT 条件的普通帧 {native[0]['eligible_ordinary']} 个。"]
        if not native[0]['eligible_ordinary']:continue
        lines+=['','| | 相隔 1 帧 | 相隔 2–3 帧 | 相隔 ≥4 帧 |','|---|---:|---:|---:|']
        for label,key in [('普通帧数','ordinary_targets'),('参考提交数','distinct_reference_commits'),('GT 转角 RMS（°）','gt_angle_rms_deg')]:
            vals=[v[key] for v in native]
            lines+=['| '+label+' | '+' | '.join('—' if v is None else (str(v) if isinstance(v,int) else f'{v:.3f}') for v in vals)+' |']
        for arm in ['native','b08_state_dense','b08_state_sparse']+[arm for arm in available if arm.startswith(('b12','b16'))]:
            if arm not in available:continue
            label=human.get(arm)
            if label is None:
                b,typ=arm.split('_',1)
                label=f"{int(b[1:])} 块·"+human.get(typ,typ)
            values=[rows[i,arm,b]['rotation_rmse_deg'] for b in BINS]
            lines+=['| '+label+' | '+' | '.join('—' if v is None else f'{v:.3f}' for v in values)+' |']
    atomic(OUT/'role_or_age.md','\n'.join(lines)+'\n')


def read_complete(mark):
    return load_json(mark).get('complete',False)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--watch',action='store_true')
    args=ap.parse_args()
    signature=None
    while True:
        marks=tuple((str(p),p.stat().st_mtime_ns) for _,_,p,_ in paths())
        if marks!=signature:
            update()
            from check_write_outputs import compare
            result=compare()
            if not result['all_pass']:print('real-trace invariant needs inspection:',result,flush=True)
            print('updated',len(marks),'scene/arm pairs;',result['tested'],'real write checks',flush=True)
            signature=marks
        if not args.watch:break
        state=load_json(OUT/'gpu_status.json')
        if state['phase']=='waiting_for_jobs' and not state.get('pending'):break
        time.sleep(20)


if __name__=='__main__':main()
