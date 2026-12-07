"""Resumable KITTI quality comparisons with a dedicated isolated timing sequence."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import fcntl
import json
import os
import subprocess
import time
import traceback
from pathlib import Path
import numpy as np
from layout import ROOT,OLD,OUT,read,save,candidate,layouts

HERE=Path(__file__).resolve().parent
BASE=ROOT/'evaluation/lingbot2_vs_abot_20261130'
METRICS=('ate_m','rpe_translation_m','rpe_rotation_deg')
records=sorted((r for r in read(BASE/'manifest.json') if r['dataset']=='kitti'),key=lambda r:r['frames'])
assert len(records)==11 and sum(r['frames'] for r in records)==23201
def status(phase,**values):
    save(OUT/'status.json',dict(phase=phase,updated_unix=time.time(),**values))

def stats(folder,record):
    info=read(folder/'inference.json')
    assert info['frames']==record['frames'] and info['frame_list_sha256']==record['frame_list_sha256']
    times=np.load(folder/'forward_seconds.npy')
    assert len(times)==info['frames'] and np.isfinite(times).all() and min(times)>0
    metrics=read(folder/'metrics.json')['pose']
    return dict(**metrics,fps=float(1/times.mean()),peak_gib=read(folder/'efficiency.json')['peak_allocated_gib'])

def store_table(rows):
    temp=OUT/'per_sequence.tmp'
    with temp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    temp.replace(OUT/'per_sequence.csv')

def measure(v,rows,base,totals):
    cid=v['id']
    if cid in totals:return totals[cid]
    status('preparing_maps',candidate=cid,blocks=v['blocks'])
    spec=OUT/'specs'/(cid+'.json')
    if not spec.exists():save(spec,v)
    if 'maps' not in read(spec):
        subprocess.run(['bash',str(HERE/'run_fit.sh'),str(spec)],check=True)
    per=[]
    def evaluate_sequence(r,concurrent):
        dest=OUT/'results'/cid/r['scene']
        dest.mkdir(parents=True,exist_ok=True)
        mf=BASE/'data/kitti'/r['scene']/'manifest.json'
        if not (dest/'inference.json').exists():
            save(dest/'execution.json',dict(concurrent_quality=concurrent))
            cmd=['bash',str(BASE/'run_worker.sh'),'lingbot2_prune','--prune-spec',str(spec),'--manifest',str(mf),'--output',str(dest)]
            with (dest/'worker.log').open('a') as log:
                subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        if not (dest/'metrics.json').exists():
            subprocess.run([str(ROOT/'env/abot-recon/bin/python'),str(BASE/'score.py'),'--manifest',str(mf),'--output',str(dest)],check=True)
        native=read(dest/'inference.json')['native']
        orig=read(BASE/'results/kitti'/r['scene']/'lingbot2/inference.json')['native']
        assert native['pruning_spec']==read(spec)
        assert native['persistent_raw_ids']==orig['persistent_raw_ids'] and native['checkpoint_sha256']==orig['checkpoint_sha256']
        row=dict(candidate=cid,blocks=v['blocks'],scene=r['scene'],frames=r['frames'],**stats(dest,r))
        tag=dest/'execution.json'
        if tag.exists() and read(tag)['concurrent_quality']:
            row['fps']=None
        return row

    def collect(row):
        per.append(row)
        rows[(cid,row['scene'])]=row
        store_table(list(rows.values()))

    decision=OUT/'concurrency_trial/decision.json'
    workers=read(decision)['workers'] if decision.exists() else 1
    def progress(active):
        status('kitti',candidate=cid,blocks=v['blocks'],active_scenes=active,finished_sequences=len(per),
               total_sequences=11,completed_configs=len(totals))
    if workers==2:
        # Keep sequence 10 isolated across every layout. No contended FPS in the comparison table.
        quality=sorted((r for r in records if r['scene']!='10'),key=lambda r:-r['frames'])
        with ThreadPoolExecutor(2) as pool:
            todo=iter(quality)
            active={}
            def submit():
                r=next(todo,None)
                if r is not None:
                    active[pool.submit(evaluate_sequence,r,True)]=r['scene']
            submit();submit()
            while active:
                progress(list(active.values()))
                f=next(as_completed(active))
                del active[f]
                collect(f.result())
                submit()
        single=[r for r in records if r['scene']=='10']
    else:
        single=records
    for r in single:
        progress([r['scene']])
        collect(evaluate_sequence(r,False))
    avg={k:float(np.mean([u[k] for u in per])) for k in (*METRICS,'peak_gib')}
    ratio={k:avg[k]/base[k] for k in avg}
    if all(u['fps'] is not None for u in per):
        avg['fps']=float(np.mean([u['fps'] for u in per]))
        ratio['fps']=avg['fps']/base['fps']
    avg['fps_kitti10_isolated']=next(u['fps'] for u in per if u['scene']=='10')
    ratio['fps_kitti10_isolated']=avg['fps_kitti10_isolated']/rows[('original','10')]['fps']
    changes=[{k:row[k]-rows[('original',row['scene'])][k] for k in METRICS} for row in per]
    res=dict(candidate=v,macro=avg,ratios=ratio,worse_sequences={k:sum(c[k]>0 for c in changes) for k in METRICS},
             quality_pass=ratio["ate_m"]<=1.10,efficiency_pass=ratio['fps_kitti10_isolated']>1.05)
    totals[cid]=res
    save(OUT/'completed.json',totals)
    print(cid,avg,ratio,flush=True)
    return res

def main():
    lock=(OUT/'queue.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows={}
    totals=read(OUT/'completed.json') if (OUT/'completed.json').exists() else {}
    for entry in totals.values():
        entry['quality_pass']=entry['ratios']['ate_m']<=1.10
    if totals:
        save(OUT/'completed.json',totals)
    for r in records:
        loc=BASE/'results/kitti'/r['scene']/'lingbot2'
        row=dict(candidate='original',blocks=0,scene=r['scene'],frames=r['frames'],**stats(loc,r))
        rows[('original',r['scene'])]=row
    base={k:float(np.mean([u[k] for u in rows.values()])) for k in (*METRICS,'fps','peak_gib')}
    if (OUT/'per_sequence.csv').exists():
        with (OUT/'per_sequence.csv').open() as f:
            for row in csv.DictReader(f):rows[(row['candidate'],row['scene'])]=row if row['candidate']!='original' else rows[('original',row['scene'])]
    store_table(list(rows.values()))
    def budget(b):
        plan=layouts(b)
        save(OUT/'layouts'/f'{b:02}.json',plan)
        results=[measure(v,rows,base,totals) for v in plan]
        multi=[x for x in results if len(x['candidate']['cuts'])>1]
        if multi:
            # Select the layout with the lowest complete KITTI macro ATE.
            best=min(multi,key=lambda x:x['macro']['ate_m'])
            v=best['candidate']
            results.append(measure(candidate(b,v['cuts'],v['kind'],'sequential'),rows,base,totals))
        return any(x['quality_pass'] for x in results)
    passes={}
    passes[12]=budget(12)
    for b in (10,8,6,4,2):
        if any(passes.values()):break
        passes[b]=budget(b)
    misses=0
    for b in range(14,39,2):
        passes[b]=budget(b)
        misses=0 if passes[b] else misses+1
        if misses>=2:break
    good=[v for v in totals.values() if v['quality_pass']]
    fast=[v for v in good if v['efficiency_pass']]
    final=dict(coverage=passes,largest_pose_passing=max([v['candidate']['blocks'] for v in good],default=0),
               largest_quality_and_speed_passing=max([v['candidate']['blocks'] for v in fast],default=0),
               conditions='KITTI 11-sequence macro ATE <=1.10x original; RPE diagnostic only; isolated KITTI 10 speed >1.05x separately. Same KITTI used to compare/select layouts; empirical bound.')
    save(OUT/'final.json',final)
    status('complete',**final)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        last=read(OUT/'status.json') if (OUT/'status.json').exists() else {}
        status('error',message=str(exc),last=last)
        traceback.print_exc()
        raise
