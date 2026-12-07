"""Run resumable independent quality jobs; vacate the GPU before the official timing stage."""
import argparse
import fcntl
import json
import os
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/lingbot_prune_streaming'
OFFICIAL = ROOT/'outputs/lingbot2_pruning_limit_resume/status.json'
SHARED = Path('/tmp/lingbot_research_gpu.lock')


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(path)


def submit(job):
    with (OUT/'job_edit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        dest=OUT/'jobs.json'
        current=read(dest) if dest.exists() else []
        for row in current:
            if row['id']==job['id']:
                assert row==job, f"Job id reused: {job['id']}"
                return
        current.append(job)
        save(dest,current)


def free_mib():
    return int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,nounits,noheader'],text=True).strip())


def allowed(lock):
    # When there is no official work, take the same exclusive lock all official
    # dispatchers require. Previously running dispatchers hold it across jobs.
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return True, 'exclusive'
    except BlockingIOError:
        pass
    try:
        s=read(OFFICIAL)
        on_disk=ROOT/'outputs/lingbot2_pruning_limit_resume/concurrency_trial/decision.json'
        active=s.get('active_scenes',[])
        permitted=(s['phase']=='kitti' and bool(active) and '10' not in active and
                   int(s['finished_sequences'])<=7 and read(on_disk)['workers']==2)
        return permitted,'official_quality' if permitted else 'official_reservation'
    except (OSError,ValueError,KeyError):
        return False,'official_unknown'


def terminate(child):
    if child.poll() is not None:
        return
    os.killpg(child.pid,signal.SIGTERM)
    try:
        child.wait(4)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid,signal.SIGKILL)
        child.wait(4)


def run_queue():
    OUT.mkdir(exist_ok=True,parents=True)
    done=OUT/'jobs_done'
    logs=OUT/'job_logs'
    done.mkdir(exist_ok=True)
    logs.mkdir(exist_ok=True)
    child=None
    attempts={}
    with (OUT/'supervisor.lock').open('a') as single, SHARED.open('a') as shared:
        fcntl.flock(single,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def halt(*_):
            raise KeyboardInterrupt
        for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):
            signal.signal(sig,halt)
        try:
            changed=None
            while True:
                plan=read(OUT/'jobs.json')
                pending=[j for j in plan if not (done/(j['id']+'.json')).exists()]
                ready=[j for j in pending if all((ROOT/p).is_file() for p in j['ready']) and time.time()>=attempts.get(j['id'],(0,0))[1]]
                ready.sort(key=lambda j:j.get('priority',50))
                permit,reason=allowed(shared)
                if not ready or not permit:
                    fcntl.flock(shared,fcntl.LOCK_UN)
                    phase='waiting_for_gpu' if ready else ('waiting_for_files' if pending else 'waiting_for_jobs')
                    state=(phase,reason,tuple(j['id'] for j in pending))
                    if state!=changed:
                        save(OUT/'gpu_status.json',dict(phase=phase,reason=reason,pending=list(state[2]),updated=time.time()))
                        changed=state
                    time.sleep(2)
                    continue
                free=free_mib()
                if free<24576:
                    fcntl.flock(shared,fcntl.LOCK_UN)
                    time.sleep(3)
                    continue
                job=ready[0]
                jid=job['id']
                with (logs/(jid+'.log')).open('a',buffering=1) as fp:
                    print('starting',jid,reason,'free MiB',free,time.time(),flush=True)
                    child=subprocess.Popen(job['argv'],stdout=fp,stderr=subprocess.STDOUT,cwd=ROOT,start_new_session=True)
                    save(OUT/'gpu_status.json',dict(phase='running',job=jid,pid=child.pid,reason=reason,free_mib_at_launch=free,updated=time.time()))
                    interrupted=False
                    last_memory_check=time.monotonic()
                    while child.poll() is None:
                        ok,_=allowed(shared)
                        if time.monotonic()-last_memory_check>=5:
                            ok=ok and free_mib()>=8192
                            last_memory_check=time.monotonic()
                        if not ok:
                            terminate(child)
                            interrupted=True
                            print('yielded all side GPU work',jid,time.time(),flush=True)
                            break
                        time.sleep(.5)
                    if not interrupted:
                        if child.returncode==0:
                            save(done/(jid+'.json'),dict(id=jid,complete=True,finished=time.time(),argv=job['argv']))
                            print('completed',jid,time.time(),flush=True)
                        else:
                            n=attempts.get(jid,(0,0))[0]+1
                            attempts[jid]=(n,time.time()+min(300,30*n))
                            save(OUT/'last_error.json',dict(job=jid,attempt=n,returncode=child.returncode,log=str(logs/(jid+'.log')),time=time.time()))
                            print('job failed',jid,child.returncode,attempts[jid],flush=True)
                    child=None
                fcntl.flock(shared,fcntl.LOCK_UN)
                changed=None
        finally:
            if child is not None:
                terminate(child)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--queue',action='store_true')
    ap.add_argument('--submit',help='JSON object with id, argv, ready, optional priority')
    args=ap.parse_args()
    if args.submit:
        submit(json.loads(args.submit))
    elif args.queue:
        run_queue()
    else:
        ap.error('Provide --queue or --submit')
