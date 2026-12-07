"""Borrow a GPU between official queue jobs; an independent reaper restores the queue."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/lingbot_prune_correction/stream'
ACK=OUT/'guard.json'
QUEUE='evaluation/lingbot2_pruning_limit_resume/run_queue.py'


def mark(phase, **extra):
    tmp=ACK.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(phase=phase,time=time.time(),**extra),indent=2))
    tmp.replace(ACK)
    print(phase,extra,flush=True)


def identity(pid, birth):
    try:
        p=psutil.Process(pid)
        return p if abs(p.create_time()-birth)<.005 and p.status()!=psutil.STATUS_ZOMBIE else None
    except psutil.NoSuchProcess:
        return None


def gpu_pids():
    query=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
    return [int(x) for x in query.split() if x.isdigit()]


def rescue(manager_id, manager_birth, queue_id, queue_birth, deadline):
    while time.time()<deadline and identity(manager_id,manager_birth):
        time.sleep(3)
    queue=identity(queue_id,queue_birth)
    if not queue or queue.status()!=psutil.STATUS_STOPPED:
        return
    # The independent processes are deliberately limited to our own experiments.
    for p in psutil.process_iter(['cmdline']):
        cmd=p.info['cmdline'] or []
        if any(a.endswith(('lingbot_prune_correction/refit_state.py','lingbot_prune_correction/stream_eval.py')) for a in cmd):
            try:p.terminate()
            except psutil.NoSuchProcess:pass
    queue.resume()


def queue_dispatcher():
    found=[]
    for p in psutil.process_iter(['cmdline','status']):
        args=p.info['cmdline'] or []
        if len(args)>=2 and Path(args[0]).name.startswith('python') and any(a.endswith(QUEUE) for a in args[1:]):
            found.append(p)
    if len(found)!=1:raise RuntimeError(f'expected one background KITTI dispatcher, got {found}')
    p=found[0]
    assert p.status()!=psutil.STATUS_STOPPED and 'flock' in p.parent().name()
    assert '/tmp/lingbot_research_gpu.lock' in p.parent().cmdline()
    return p


def hold():
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'interleave.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manager=psutil.Process();queue=queue_dispatcher()
        qt=queue.create_time()
        watchdog=subprocess.Popen([sys.executable,__file__,'--rescue',str(manager.pid),str(manager.create_time()),
                                   str(queue.pid),str(qt),str(time.time()+3600)],start_new_session=True,
                                  stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        child=None
        try:
            for signum in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):
                signal.signal(signum,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
            queue.suspend()
            mark('draining',queue=queue.pid,remaining=[p.pid for p in queue.children(recursive=True)],watchdog=watchdog.pid)
            until=time.time()+1200
            while time.time()<until:
                live=[p for p in queue.children(recursive=True) if p.is_running() and p.status()!=psutil.STATUS_ZOMBIE]
                if not live and not gpu_pids():break
                time.sleep(3)
            else:raise TimeoutError('active primary jobs did not drain')
            for tag,script,args in [('refit','refit_state.sh',[]),('evaluation','stream_eval.sh',['--repeat'])]:
                mark(tag,queue=queue.pid,watchdog=watchdog.pid)
                with (OUT/f'{tag}.log').open('a',buffering=1) as log:
                    child=subprocess.Popen(['bash',str(ROOT/'experiments/lingbot_prune_correction'/script),*args],
                                           stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    result=child.wait(timeout=2700)
                    if result:raise RuntimeError(f'{tag} exited with {result}')
                    child=None
            mark('finished',queue=queue.pid)
        finally:
            if child and child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL)
                    child.wait()
            p=identity(queue.pid,qt)
            if p and p.status()==psutil.STATUS_STOPPED:p.resume()
            # Once the queue is demonstrably running the independent guard may exit.
            if p and p.status()!=psutil.STATUS_STOPPED:
                watchdog.terminate()
                print('primary queue resumed',p.pid,flush=True)


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--rescue',nargs=5)
    cfg=arg.parse_args()
    if cfg.rescue:
        m,t,q,s,d=cfg.rescue;rescue(int(m),float(t),int(q),float(s),float(d))
    else:hold()
