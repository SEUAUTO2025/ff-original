"""Run one newly registered development experiment at a boundary of the serial GPU queue."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/'outputs/lingbot_spatial_recompute'
QUEUE = HERE/'priorities.json'
STATE = OUT/'priority_status.json'

def stamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def update(record):
    tmp = STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(record, indent=2)+'\n')
    tmp.replace(STATE)

def main():
    if not QUEUE.is_file() or os.environ.get('LINGBOT_PRIORITY_JOB'):
        return
    with (OUT/'.priorities.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(STATE.read_text()) if STATE.exists() else {}
        count = 0
        for key, args in json.loads(QUEUE.read_text()).items():
            prev = state.get(key, {})
            if prev.get('status') == 'complete' or prev.get('attempt',0) >= 2:
                continue
            log = OUT/'logs'/('priority_'+key+'.log')
            info = state[key] = dict(started=stamp(),attempt=prev.get('attempt',0)+1,status='running',command=args,log=str(log))
            update(state)
            env = {**os.environ,'LINGBOT_PRIORITY_JOB':'1'}
            with log.open('a') as out:
                ret = subprocess.run(args,cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT).returncode
            info.update(status='complete' if ret == 0 else 'failed',exit=ret,ended=stamp())
            update(state)
            count += 1
            if count == 3:
                break

if __name__ == '__main__':
    main()
