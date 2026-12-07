"""Read the atomic per-stream counters and recover up to two worker failures."""
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

BASE=Path(__file__).resolve().parents[2]
OUT=BASE/"outputs/lingbot2_pruning_limit_resume"
HERE=Path(__file__).resolve().parent
SESSION="lingbot_pruning_limit"


def read(path):
    return json.loads(path.read_text())


def write(name, obj):
    temp=OUT/(name+".partial")
    temp.write_text(json.dumps(obj,indent=2)+"\n")
    temp.replace(OUT/name)


def snapshot():
    status=read(OUT/"status.json")
    meta=status.get("previous",status) if status["phase"]=="error" else status
    cid=meta.get("candidate")
    progress={}
    directory=OUT/"results"/str(cid)
    for seq in sorted(directory.glob("[0-9][0-9]")):
        path=seq/"progress.json"
        if path.exists():
            p=read(path)
            progress[seq.name]={"frames":p["frame"],"total":p["total"],"status":p["status"]}
        else:
            progress[seq.name]={"frames":0,"status":"initializing"}
    status["streams"]=progress
    status["observed_frames"]=sum(sc["frames"] for sc in progress.values())
    status["candidate_frames"]=23201 if cid else None
    status["observed_at"]=time.time()
    write("live_status.json",status)
    return status


def main():
    counter=OUT/"retries.json"
    retries=read(counter) if counter.is_file() else {}
    while True:
        if (OUT/"status.json").is_file():
            s=snapshot()
            if s["phase"]=="complete":
                return
            if s["phase"]=="error" and subprocess.run(["tmux","has-session","-t",SESSION],
                     stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=0:
                cid=s.get("previous",{}).get("candidate")
                if not cid or retries.get(cid,0)>=2:
                    return
                retries[cid]=retries.get(cid,0)+1
                write("retries.json",retries)
                print("retrying",cid,time.time(),flush=True)
                subprocess.run(["tmux","new-session","-d","-s",SESSION,
                    f"cd {BASE} && exec flock /tmp/lingbot_research_gpu.lock {BASE}/env/abot-recon/bin/python -u {HERE}/run_queue.py >>{OUT}/queue.log 2>&1"],check=True)
        time.sleep(15)


if __name__=="__main__":
    main()
