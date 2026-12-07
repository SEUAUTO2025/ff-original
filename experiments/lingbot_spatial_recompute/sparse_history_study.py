"""Run, score, and dispatch an isolated native-resolution sparse-history comparison."""
from argparse import ArgumentParser
import csv
from datetime import datetime,timezone
import fcntl
import io
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/lingbot_spatial_history'
CPU='/root/miniconda3/envs/abot-lite/bin/python'
GPU_LOCK='/tmp/lingbot_research_gpu.lock'
ORDER=('dense','fixed','randphase')


def put(path,value):
    t=path.with_suffix(path.suffix+'.tmp');t.write_text(value);t.replace(path)


def read(path):return json.loads(path.read_text())


def profile():
    with (OUT/'.profile.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _build_profile()


def _build_profile():
    import numpy as np
    import score_runs
    score_runs.OUT=OUT;score_runs.main()
    summary=[];details=[]
    for meta in sorted((OUT/'runs').glob('*/*/*/*/meta.json')):
        m=read(meta);p=read(meta.parent/'spatial_quality.json');stats=m['tracking_stats']['sparse_history']
        level=[];gpu=0.
        for j,s in stats['layers'].items():
            if not s['reads'] or not s['sample_gpu_ms']: raise ValueError(f'Incomplete measured GPU history trace at {meta}')
            l=dict(group=p['group'],policy=p['policy'],scene=p['scene'],start=p['start'],layer=int(j),
                   calls=s['reads'],avg_history_tokens=s['logical_token_sum']/s['reads'],
                   avg_dense_history_tokens=s['dense_reference_sum']/s['reads'],
                   avg_anchor_tokens=s['full_anchor_token_sum']/s['reads'],
                   avg_special_tokens=s['special_token_sum']/s['reads'],
                   avg_window_tokens=s['postprefix_token_sum']/s['reads'],min_history_tokens=s['min_tokens'],
                   max_history_tokens=s['max_tokens'],sample_gpu_ms=float(np.mean(s['sample_gpu_ms'])),
                   samples=len(s['sample_gpu_ms']))
            level.append(l);details.append(l);gpu+=l['sample_gpu_ms']
        if len(level)!=11 or stats['measured_reads']!=p['frames']-p['commit_frames']:
            raise ValueError(f'Unexpected sample count at {meta}')
        record=dict(group=p['group'],mode=stats['mode'],scene=p['scene'],start=p['start'],frames=p['frames'],
                    fps=p['fps'],io_fps=p['io_fps'],ordinary_ms=p['ordinary_ms'],key_ms=p['key_ms'],
                    history_kernel_ms=gpu,tokens=level[0]['avg_history_tokens'],dense_tokens=level[0]['avg_dense_history_tokens'],
                    peak_gib=p['peak_gib'],sampled_live_gib=stats['observed_live_gpu_alloc_peak_bytes']/2**30,
                    mirror_reserved_mib=stats['supplemental_pool_bytes']/2**20,
                    mirror_active_peak_mib=stats['active_supplemental_kv_peak_bytes']/2**20,
                    ordinary_rpe_deg=p.get('ordinary_pair_rpe_deg'),rpe_deg=p['rpe_rotation_deg'],
                    rpe_m=p['rpe_translation_m'],ate_m=p['ate_m'],f1_pct=p.get('f1_5cm_pct'))
        summary.append(record)
    for name,items in [('profiles.csv',summary),('per_layer.csv',details)]:
        if items:
            buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=items[0]);w.writeheader();w.writerows(items)
            put(OUT/name,buf.getvalue())
    lines=['# 固定当前选区时压缩历史 K/V','',
           '原生 512×288，每个普通帧两段真实补算完全相同的 72 个当前 patch。仅这 11 个层对的补算支路改变历史。其余层与全部关键帧均保留完整原版 K/V 和输出。初始 8 个锚的 patch，以及所有已提交帧的 5 个特殊 token 始终完整。','',
           '后续窗口帧每个 2×4 小格保留一个 patch。fixed 与当前帧同一相位，randphase 的相位随关键帧改变。每个关键帧只在提交时采样一次；普通帧直接读页。每个历史代表点按 8 个样本的权重计入注意力。','',
           '|组别 / 片段|历史|FPS|普通 / 关键 ms|每层历史 token（实际 / 原始）|11 层历史 GPU ms|测量峰值 GiB|旋转 RPE °（普通 / 全部）|ATE m|F1 %|',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for v in summary:
        f1='—' if v['f1_pct'] is None else f"{v['f1_pct']:.2f}"
        lines.append(f"|{v['group']} / {v['scene']}|{v['mode']}|{v['fps']:.2f}|{v['ordinary_ms']:.2f} / {v['key_ms']:.2f}|{v['tokens']:.0f} / {v['dense_tokens']:.0f}|{v['history_kernel_ms']:.3f}|{v['peak_gib']:.3f}|{v['ordinary_rpe_deg']:.3f} / {v['rpe_deg']:.3f}|{v['ate_m']:.3f}|{f1}|")
    lines+=['','历史读取耗时每 13 个普通帧采样一次，合计各层独立的 GPU 事件均值，包含双分区归并；整帧 FPS 包含提交和页计划。token 数是实际输入注意力的逻辑条数。内存给出主模型与附加缓存合计的测量窗口峰值，profiles.csv 另列存活显存采样、附加页预留及有效上限。']
    put(OUT/'report.md','\n'.join(lines)+'\n')
    return summary


def gate():
    import math
    rows=profile()
    g={k:{r['scene']:r for r in rows if r['mode']==k and r['group']=='dev_128_r1'} for k in ORDER}
    if any(len(v)!=2 for v in g.values()):raise ValueError('Require all three complete dev arms')
    def ratio(metric,comp):
        return math.exp(sum(math.log(g['fixed'][s][metric]/g[comp][s][metric]) for s in g['fixed'])/2)
    numbers=dict(fps=ratio('fps','dense'),history_gpu_ms=ratio('history_kernel_ms','dense'),
                 rpe_deg_vs_dense=ratio('ordinary_rpe_deg','dense'),rpe_deg_vs_random=ratio('ordinary_rpe_deg','randphase'),
                 worst_ate_ratio=max(v['ate_m']/g['dense'][s]['ate_m'] for s,v in g['fixed'].items()),
                 indoor_f1_delta_pp=g['fixed']['7scenes/office']['f1_pct']-g['dense']['7scenes/office']['f1_pct'])
    quality=numbers['rpe_deg_vs_dense']<=1.05 and numbers['worst_ate_ratio']<=1.10 and numbers['indoor_f1_delta_pp']>=-.5
    support=numbers['fps']>=1.02 or (numbers['fps']>=.98 and (numbers['history_gpu_ms']<=.85 or numbers['rpe_deg_vs_random']<=.95))
    result=dict(numbers=numbers,pass_quality=quality,pass_support=support,transfer=quality and support)
    put(OUT/'development_gate.json',json.dumps(result,indent=2)+'\n')
    return result['transfer']


def dispatch():
    from time import sleep
    logs=OUT/'logs';logs.mkdir(parents=True,exist_ok=True)
    done=[]
    def state(phase,**kw):
        put(OUT/'state.json',json.dumps(dict(phase=phase,updated=datetime.now(timezone.utc).isoformat(),
            completed=done,**kw),indent=2)+'\n')
    def jobs(suite,nseq,n):
        for key in ORDER:
            policy=f'sparse_history.{key}_512';stage=f'{suite}_{n}_r1'
            log=logs/f'{stage}_{key}.log'
            for attempt in (1,2):
                state('running',group=stage,policy=policy,attempt=attempt,log=str(log))
                with log.open('a') as out:
                    if len(list((OUT/'runs'/stage/policy).glob('*/*/meta.json')))==nseq:
                        print('Reusing complete measured poses and timing data',file=out,flush=True)
                        code=0
                    else:
                        code=subprocess.run(['bash',str(HERE/'sparse_history_run.sh'),policy,'--suite',suite,'--frames',str(n)],
                                            cwd=ROOT,stdout=out,stderr=subprocess.STDOUT).returncode
                    if code==0:
                        score=subprocess.run([CPU,str(Path(__file__)),'score'],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
                        if score.returncode==0 and len(list((OUT/'runs'/stage/policy).glob('*/*/spatial_quality.json')))==nseq:break
                if attempt==2:raise RuntimeError(f'Failed {stage} {policy}, details in {log}')
                sleep(3)
            done.append(f'{stage}/{key}')
    with (OUT/'.dispatcher.lock').open('a') as own,open(GPU_LOCK,'a') as gpu:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state('waiting_for_shared_gpu_lock',lock=GPU_LOCK,
              transfer_rule='RPE vs dense <= 1.05; both ATE <= 1.10; 7Scenes F1 delta >= -0.5pp. Additionally FPS >=1.02x or FPS >=.98x plus history GPU <=.85x or RPE vs randomized history <=.95x. Ratios are geometric means across dev unless noted.')
        fcntl.flock(gpu,fcntl.LOCK_EX)
        try:
            jobs('dev',2,128)
            advance=gate()
            if advance:jobs('transfer',3,192)
            state('finished',transfer=advance)
        except Exception as err:
            state('failed',reason=repr(err));raise


def watch():
    from time import sleep
    status=OUT/'monitor.json'
    last=None
    with (OUT/'.monitor.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            paths=sorted((OUT/'runs').glob('*/*/*/*/meta.json'))
            now=tuple((str(p),p.stat().st_mtime_ns) for p in paths)
            terminal=(OUT/'state.json').exists() and read(OUT/'state.json')['phase'] in ('finished','failed')
            try:
                if last!=now or terminal:
                    rows=profile();last=now
                marker=dict(phase='complete' if terminal else 'watching',scored=len(rows),
                    updated=datetime.now(timezone.utc).isoformat(),groups={g:sum(1 for r in rows if r['group']==g)
                    for g in sorted({r['group'] for r in rows})})
            except (OSError,ValueError,KeyError) as err:
                marker=dict(phase='retry',error=repr(err),updated=datetime.now(timezone.utc).isoformat())
            put(status,json.dumps(marker,indent=2)+'\n')
            if terminal:return
            sleep(10)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    command=sys.argv.pop(1)
    if command=='run':
        import run_cases
        run_cases.OUT=OUT;run_cases.main()
    elif command=='score':profile()
    elif command=='dispatch':dispatch()
    elif command=='watch':watch()
    else:raise ValueError(command)
