"""Resumable ordered GPU jobs; an independent CPU worker scores finished traces."""
import argparse
import json
import fcntl
from pathlib import Path
import subprocess
import time
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
EVAL=ROOT/'evaluation/lingbot2_vs_abot_20261130'
HERE=ROOT/'evaluation/lingbot2_research'
OUT=ROOT/'outputs/lingbot2_research'
def load(p):
    return json.loads(p.read_text())
def write(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(p)

def queue():
    jobs=[]
    lines=(HERE/'queue.tsv').read_text().splitlines()
    for line in lines:
        if not line.strip() or line.startswith('#'): continue
        policy,scope,rep=line.split()
        manifests=sorted((EVAL/'data').glob(scope+'/manifest.json'))
        assert manifests,scope
        for path in manifests:
            seq=str(path.parent.relative_to(EVAL/'data'))
            job=(policy,seq,rep)
            if job not in jobs: jobs.append(job)
    return jobs

def work(mode):
    while True:
        acted=False
        pending=False
        for policy, seq, rep in queue():
            folder=OUT/rep/policy/seq
            folder.mkdir(exist_ok=True,parents=True)
            marker=folder/('inference.json' if mode=='gpu' else 'metrics.json')
            if marker.exists() or (folder/(mode+'.failed')).exists(): continue
            if mode=='cpu' and not (folder/'inference.json').exists():
                if not (folder/'gpu.failed').exists():pending=True
                continue
            manifest=EVAL/'data'/seq/'manifest.json'
            if mode=='gpu':
                cmd=['bash',str(HERE/'worker.sh'),policy,'--model','lingbot2','--manifest',str(manifest),'--output',str(folder)]
            else:
                cmd=[str(ROOT/'env/abot-recon/bin/python'),str(EVAL/'score.py'),'--manifest',str(manifest),'--output',str(folder)]
            with (Path('/tmp/lingbot_research_gpu.lock') if mode=='gpu' else OUT/'cpu.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if marker.exists(): continue
                write(OUT/(mode+'_status.json'),dict(policy=policy,sequence=seq,run=rep,time=time.time()))
                with (folder/('infer.log' if mode=='gpu' else 'score.log')).open('w') as log:
                    rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT).returncode
                if rc or not marker.exists():
                    attempts=folder/(mode+'.attempts')
                    n=int(attempts.read_text())+1 if attempts.exists() else 1
                    attempts.write_text(str(n))
                    if n>=2: (folder/(mode+'.failed')).write_text(str(rc))
            acted=True
            break
        if mode=='cpu' and acted: report()
        if not acted and not pending:break
        if not acted:time.sleep(5)
    write(OUT/(mode+'_status.json'),dict(status='queue_complete',time=time.time()))

def report():
    rows=[]
    for path in sorted(OUT.glob('r*/*/*/*/metrics.json')):
        rep,policy,dataset,scene=path.relative_to(OUT).parts[:4]
        def row(folder):
            data=load(folder/'metrics.json')
            times=np.load(folder/'forward_seconds.npy')
            perf=load(folder/'efficiency.json')
            dense=data.get('dense',{}).get('geometry_sim3_icp',{})
            return dict(**data['pose'],fps=len(times)/times.sum(),mem=perf['peak_allocated_gib'],
                        n=len(times),f1_5cm=dense.get('f1_05_percent'))
        current=row(path.parent)
        fresh=OUT/'r1/native'/dataset/scene
        base=fresh if (fresh/'metrics.json').exists() else EVAL/'results'/dataset/scene/'lingbot2'
        original=row(base)
        rows.append(dict(run=rep,policy=policy,sequence=dataset+'/'+scene,reference=str(base.relative_to(ROOT)),
                         result=current,baseline=original,fps_gain_percent=100*(current['fps']/original['fps']-1),
                         ate_change_percent=100*(current['ate_m']/original['ate_m']-1)))
    write(OUT/'results.json',rows)

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='report':report()
    else:work(mode)
