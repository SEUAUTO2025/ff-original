"""Serial development, frozen out-of-sample confirmation and paired repeats on GPU 0."""
import csv
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/lingbot_spatial_recompute'
LOG=OUT/'logs'
CPU='/root/miniconda3/envs/abot-lite/bin/python'
NATIVE='fast_region.native'
SINGLE='differential.temporal_first_512'
DOUBLE='differential.temporal_two_512'

def p(name):return 'sparse_recompute.'+name+'_512'
def utc():return datetime.now(timezone.utc).isoformat(timespec='seconds')
def save(name,data):
    path=OUT/name;tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def main():
    LOG.mkdir(exist_ok=True,parents=True)
    with open(OUT/'.dispatcher.lock','a') as unique,open('/tmp/lingbot_research_gpu.lock','a') as gpu:
        fcntl.flock(unique,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(gpu,fcntl.LOCK_EX)
        done=[];failed=[];start=utc()
        def state(phase,**kw):
            save('status.json',dict(phase=phase,started=start,updated=utc(),completed=done,failed=failed,**kw))
        def score():
            with (LOG/'scoring.log').open('a') as log:
                subprocess.run([CPU,'-u',str(HERE/'score_runs.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        def job(policy,suite='dev',n=128,rep=1):
            gid=f'{suite}_{n}_r{rep}';key=gid+'_'+policy;log=LOG/(key+'.log')
            args=['bash',str(HERE/'run_cases.sh'),policy,'--suite',suite,'--frames',str(n),'--repeat',str(rep)]
            required={'dev':2,'transfer':3,'test':5}[suite]
            for attempt in (1,2):
                state('running',current=key,attempt=attempt,log=str(log))
                print(utc(),key,attempt,flush=True)
                try:
                    finished=list((OUT/'runs'/gid/policy).glob('*/*/meta.json'))
                    if len(finished)!=required:
                        with log.open('a') as f:
                            subprocess.run(args,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
                    if len(list((OUT/'runs'/gid/policy).glob('*/*/meta.json'))) != required:
                        raise ValueError('Missing an expected per-sequence result')
                    score();done.append(key);return True
                except (OSError,subprocess.CalledProcessError,ValueError) as err:
                    print(utc(),key,'failed',str(err),flush=True)
            failed.append(key)
            return False
        def probe(scene,idx,schedule='two',length=48):
            key=f'probe_{schedule}_{scene.replace("/","_")}_{idx}'
            folder=OUT/'probes'/schedule/scene
            modes='native base all_tokens special all_patch mean_patch rolled_patch pgrid@.125 pgrid.mean@.125 pgrid.center@.125 pgrid.spread@.125 prandom0.mean@.125 prandom1.mean@.125 pgrid@.25 pgrid.mean@.25 pgrid.center@.25 pgrid.spread@.25 pchange@.25 presidual@.25 prandom0@.25 prandom1@.25'.split()
            cmd=['bash',str(HERE/'run_probe.sh'),'--scene',scene,'--start',str(idx),'--length',str(length),'--schedule',schedule,'--output',str(folder),'--modes',*modes]
            if '_seq-' in scene:
                cmd+=['--manifest-root',str(ROOT/'outputs/lingbot2_internal_compute/inputs')]
            flags={}
            for attempt in (1,2):
                state('diagnostic',current=key,attempt=attempt)
                try:
                    with (LOG/(key+'.log')).open('a') as f:
                        subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
                    done.append(key);return
                except subprocess.CalledProcessError as exc:
                    flags['last_exit']=exc.returncode
            print('probe failed',key,flags,flush=True);failed.append(key)
        for policy in [NATIVE,SINGLE,DOUBLE]:job(policy)
        probe('kitti/09',640)
        probe('7scenes/office',256)
        starters=[
            p('change8_two'),p('random8s0_two'),p('uniform8_two'),
            p('global-uniform8_two'),p('both-uniform8_two'),
            p('last-uniform8_two'),p('last-global-uniform8_two'),
            p('last-change8_two'),p('last-random8s0_two'),
            p('innovation8_two'),p('random8s1_two'),
            p('change8_first'),p('random8s0_first'),
            p('change4_two'),p('random4s0_two'),
        ]
        for policy in starters:job(policy)
        for scene,idx in [('kitti/02',1165),('7scenes/fire_seq-03',64),('vbr/diag_train0_processed_aligned',256)]:probe(scene,idx)
        # Extra registered arms can be added by the experiment implementation
        # before development is frozen. They run only on development data first.
        extra=HERE/'extra_policies.txt'
        if extra.exists():
            for name in extra.read_text().splitlines():
                if name and not name.startswith('#') and p(name) not in starters:job(p(name))
        with (OUT/'metrics.csv').open() as f:
            rows=[r for r in csv.DictReader(f) if r['group']=='dev_128_r1']
        by={}
        for r in rows:by.setdefault(r['policy'],{})[r['scene']]=r
        base=by[NATIVE]
        def metrics(pol):
            g=by[pol]
            def fraction(field):
                return sum(float(v[field])/float(base[s][field]) for s,v in g.items())/len(g)
            return dict(policy=pol,rpe_ratio=fraction('rpe_rotation_deg'),ate_ratio=fraction('ate_m'),
                        latency_ratio=sum(1/float(v['fps']) for v in g.values())/sum(1/float(v['fps']) for v in base.values()),
                        f1_delta=float(g['7scenes/office']['f1_5cm_pct'])-float(base['7scenes/office']['f1_5cm_pct']))
        values=[metrics(k) for k,v in by.items() if k.startswith('sparse_recompute.') and len(v)==2 and '.random' not in k and '-random' not in k]
        # Prioritization, not evidence of success. Freeze before reading any transfer/test results.
        eligible=[v for v in values if v['latency_ratio']<=1.03 and v['f1_delta']>=-2.0 and v['ate_ratio']<=1.15]
        def rank(v):return v['rpe_ratio']+.5*v['latency_ratio']+.25*v['ate_ratio']
        chosen=sorted(eligible or values,key=rank)[:2]
        save('development_selection.json',dict(frozen=utc(),comparison_group='dev_128_r1',candidates=values,selected=chosen,
            explanation='Ranking chooses a limited independent check. Failing to beat the native or uniform baselines stays a negative result.'))
        def random_peer(k):
            import re
            variant=k.split('.',1)[1]
            m=re.fullmatch(r'((?:[a-z]+-)*)([a-z]+)([48])_(first|two)_512',variant)
            if not m:return None
            prefix,_,den,sched=m.groups()
            return p(f'{prefix}random{den}s0_{sched}')
        checks=list(dict.fromkeys([NATIVE,SINGLE,DOUBLE]+[w for v in chosen for w in (v['policy'],random_peer(v['policy'])) if w]))
        for pol in checks:job(pol,'transfer',192)
        # Separate test set, identical frozen policies and denominators irrespective of the transfer outcome.
        for pol in reversed(checks):job(pol,'test',256)
        for pol in reversed(checks):job(pol,'dev',128,2)
        state('finished' if not failed else 'finished_with_errors',selected=chosen)
if __name__=='__main__':
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='1')
    main()
