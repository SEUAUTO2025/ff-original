"""Confirm whether a cheap extra patch-wise channel projection helps at native resolution."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'outputs/lingbot_spatial_recompute'
LOG = OUT / 'logs'
PY = '/root/miniconda3/envs/abot-lite/bin/python'
GPU_LOCK = '/tmp/lingbot_research_gpu.lock'
NATIVE = 'fast_region.native'
DEV_SCENES = {'7scenes/office', 'kitti/09'}
COUNT = {'dev': 2, 'transfer': 3, 'test': 5}

def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def save(path, obj):
    with NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')
    Path(f.name).replace(path)

def policies(schedule):
    return [f'differential.temporal_{schedule}_512', f'lightweight_patch.read32_{schedule}_512',
            f'lightweight_patch.unread32_{schedule}_512']

def paired_metrics(rows, candidate, control):
    c, b = rows[candidate], rows[control]
    if set(c)!=DEV_SCENES or set(b)!=DEV_SCENES:
        raise ValueError('Development comparison lacks a paired sequence')
    def ratio(field):
        return sum(float(c[s][field])/float(b[s][field]) for s in c)/len(c)
    for s in c:
        if (c[s]['start'],c[s]['frames'],c[s]['commit_frames'])!=(b[s]['start'],b[s]['frames'],b[s]['commit_frames']):
            raise ValueError('Development comparison has unpaired schedules')
    return dict(rpe_ratio=ratio('rpe_rotation_deg'),ate_ratio=ratio('ate_m'),
                latency_ratio=sum(1/float(c[s]['fps']) for s in c)/sum(1/float(b[s]['fps']) for s in c),
                office_F1_delta_pp=float(c['7scenes/office']['f1_5cm_pct'])-float(b['7scenes/office']['f1_5cm_pct']))

def freeze():
    target=OUT/'lightweight_selection.json'
    if target.exists():
        return json.loads(target.read_text())
    with (OUT/'metrics.csv').open() as f:
        rows={}
        for r in csv.DictReader(f):
            if r['group']=='dev_128_r1':
                rows.setdefault(r['policy'],{})[r['scene']]=r
    estimates=[]
    for sched in ('two','first'):
        base,read,unread=policies(sched)
        record={'schedule':sched,'unread':unread,'vs_base':paired_metrics(rows,unread,base),
                'vs_read':paired_metrics(rows,unread,read),'vs_native':paired_metrics(rows,unread,NATIVE)}
        gains=record['vs_base'],record['vs_read']
        record['eligible']=all(x['latency_ratio']<=1.05 and x['ate_ratio']<=1.05 and x['office_F1_delta_pp']>=-0.5 for x in gains)
        record['worst_rpe_ratio']=max(x['rpe_ratio'] for x in gains)
        estimates.append(record)
    best=min(estimates,key=lambda x:(not x['eligible'],x['worst_rpe_ratio'],x['vs_native']['latency_ratio']))
    chosen={'frozen_at':now(),'development_group':'dev_128_r1','schedule':best['schedule'],'candidates':estimates,
            'selection':'Select using only KITTI 09 and 7Scenes office. Prioritize throughput within 5%, ATE degradation <=5%, office F1 loss <=0.5pp versus both same-schedule controls, then minimize worse of the two adjacent rotation RPE ratios. If neither meets guards, select least-worse RPE for a labeled negative check. Freeze stage schedule before reading either subsequent suite. Compare same-schedule read, unread, baseline and native in both suites.'}
    save(target,chosen)
    return chosen

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dev-only',action='store_true',help='Fill all development arms without freezing a selection')
    cfg=p.parse_args()
    LOG.mkdir(parents=True,exist_ok=True)
    state_file=OUT/('lightweight_dev_status.json' if cfg.dev_only else 'lightweight_status.json')
    started=now();done=[];failed=[]
    def state(phase,**kw):
        save(state_file,dict(phase=phase,started=started,updated=now(),completed=done,failed=failed,**kw))
    def job(pol,suite,n,repeat=1):
        gid=f'{suite}_{n}_r{repeat}';key=f'{gid}_{pol}'
        folder=OUT/'runs'/gid/pol;log=LOG/(key+'.log')
        for attempt in (1,2):
            state('running',job=key,attempt=attempt,log=str(log))
            try:
                if len(list(folder.glob('*/*/meta.json')))!=COUNT[suite]:
                    cmd=['bash',str(HERE/'run_cases.sh'),pol,'--suite',suite,'--frames',str(n),'--repeat',str(repeat)]
                    with log.open('a') as f:
                        subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
                if len(list(folder.glob('*/*/meta.json')))!=COUNT[suite]:
                    raise ValueError('Expected sequence output missing')
                with (LOG/'lightweight_score.log').open('a') as f:
                    subprocess.run([PY,'-u',str(HERE/'score_runs.py')],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
                done.append(key);return True
            except (subprocess.CalledProcessError,OSError,ValueError) as e:
                print(now(),key,repr(e),flush=True)
        failed.append(key);return False
    def jobs_for(group,n,pols,repeat=1):
        return all([job(pol,group,n,repeat) for pol in pols])
    with (OUT/('.lightweight_dev.lock' if cfg.dev_only else '.lightweight_dispatch.lock')).open('a') as unique, open(GPU_LOCK,'a') as gpu:
        fcntl.flock(unique,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state('waiting_for_gpu_lock',gpu_lock=GPU_LOCK)
        fcntl.flock(gpu,fcntl.LOCK_EX)
        try:
            two=policies('two');first=policies('first')
            if not jobs_for('dev',128,[two[1],two[2],first[2],first[1],NATIVE,two[0],first[0]]):
                raise RuntimeError('Development incomplete after retries')
            if cfg.dev_only:
                state('finished_dev_only');return
            osel=freeze()
            b,r,u=policies(osel['schedule'])
            jobs_for('transfer',192,[b,r,u,NATIVE]);jobs_for('test',256,[NATIVE,u,r,b]);jobs_for('dev',128,[u,r,b,NATIVE],2)
            state('finished_with_errors' if failed else 'finished',selection=osel['schedule'])
        except Exception as e:
            state('error',message=repr(e));raise

if __name__=='__main__':
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='1')
    main()
