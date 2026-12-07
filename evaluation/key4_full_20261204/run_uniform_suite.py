"""Resume full LingBot Key4 evaluations with the released Uniform320 commit IDs."""
import csv
import fcntl
import json
import os
import subprocess
import traceback
from statistics import mean

import numpy as np
from run_suite import ROOT, BASE, HERE, SCORER, read, write, utc

OUT = ROOT / 'outputs/lingbot_key4_uniform320'
ARM = 'key4_uniform_history'


def validate(row, folder):
    info = read(folder/'inference.json')
    assert info['strategy'] == ARM and info['status'] == 'complete'
    assert all(info[k] == row[k] for k in ('scene','dataset','frames','frame_list_sha256'))
    orig = BASE/'results'/row['dataset']/row['scene']/'lingbot2'
    ids = read(orig/'inference.json')['native']['persistent_raw_ids']
    with np.load(folder/'routing.npz') as routes:
        assert np.array_equal(np.flatnonzero(routes['committed']), ids)
        refresh = np.arange(row['frames']) < 8
        refresh[11::4] = True
        assert np.array_equal(routes['scheduled_refresh'],refresh)
        assert np.array_equal(routes['scheduled'], refresh | routes['committed'])
        assert np.all(routes['scheduled'].astype(int)+routes['tracked']+routes['fallback']==1)
    metrics = read(folder/'metrics.json')
    assert metrics['status']=='complete' and metrics['frames']==row['frames']
    result = dict(dataset=row['dataset'],scene=row['scene'],frames=row['frames'],**metrics['pose'])
    if row['dataset']=='7scenes':
        result.update(metrics['dense']['geometry_sim3_icp'])
    return result


def report(rows):
    tmp = OUT/'per_sequence.tmp'
    with tmp.open('w') as f:
        w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(OUT/'per_sequence.csv')
    summary={}
    for ds in dict.fromkeys(row['dataset'] for row in rows):
        subset=[row for row in rows if row['dataset']==ds]
        summary[ds]=dict(scored=len(subset), **{k:mean(row[k] for row in subset) for k in subset[0] if k not in ('scene','dataset','frames')})
    write(OUT/'summary.json',summary)


def main():
    OUT.mkdir(exist_ok=True)
    lock=(OUT/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    records=sorted(read(BASE/'manifest.json'),key=lambda r:(r['frames'],r['dataset'],r['scene']))
    assert len(records)==25
    rows=[]
    pending=[]
    errors=[]
    for r in records:
        folder=OUT/'results'/r['dataset']/r['scene']
        folder.mkdir(parents=True,exist_ok=True)
        if (folder/'metrics.json').exists():
            rows.append(validate(r,folder))
        else:
            pending.append((r,folder))
    if rows: report(rows)
    def status(phase,**kw):
        write(OUT/'status.json',dict(updated=utc(),phase=phase,completed=len(rows),total=len(records),failures=errors,**kw))
    for row,folder in pending:
        args=['--manifest',str(BASE/'data'/row['dataset']/row['scene']/'manifest.json'),'--output',str(folder)]
        for attempt in (1,2):
            try:
                with (folder/'worker.log').open('a') as log:
                    def step(phase,cmd):
                        status(phase,current=f"{row['dataset']}/{row['scene']}",attempt=attempt, progress_file=str(folder/'progress.json'))
                        subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
                    if not (folder/'inference.json').exists():
                        step('inference',['bash',str(HERE/'run_ling.sh'),'--uniform-history',*args])
                    step('scoring',[SCORER,str(HERE/'score_sequence.py'),*args])
                result=validate(row,folder)
                break
            except Exception as exc:
                traceback.print_exc()
                if attempt==2:errors.append(dict(scene=row['scene'],error=str(exc)))
        else:continue
        rows.append(result)
        report(rows)
    status('finished_with_errors' if errors else 'complete')

if __name__=='__main__':
    os.environ.update(OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='4',MPLBACKEND='Agg')
    main()
