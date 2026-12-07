"""Incrementally refresh CPU-only counterfactual routing scores when a paired scene is ready."""
import datetime
import fcntl
import json
from pathlib import Path
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
OUT=ROOT/"outputs/lingbot_spatial_recompute"
DEST=OUT/"probe_analysis"
PROBES=OUT/"probes/two"
SCENES=("kitti/09","7scenes/office","kitti/02","7scenes/fire_seq-03","vbr/diag_train0_processed_aligned")


def signature():
    seen={}
    for family in ("quadrant","phase"):
        for scene in SCENES:
            folder=PROBES/scene
            done=lambda mode:(folder/mode/"meta.json").is_file()
            if family=="quadrant":
                ready=all(done(f"q{i}@.25") for i in range(4))
            else:
                ready=all(done(f"pphase{i}@.25") for i in (0,1,3)) and (done("pphase2@.25") or done("pgrid@.25"))
            if ready and done("native") and done("base"):
                seen[family,scene]=tuple(done(arm) for arm in ("uniform@.25","change@.25","pgrid@.25","pchange@.25","pphase2@.25"))
    return seen


def state(phase,sig,**kwargs):
    payload=dict(phase=phase,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 ready={f:[s for ff,s in sig if f==ff] for f in ("quadrant","phase")},**kwargs)
    tmp=DEST/"routing_watch.tmp";tmp.write_text(json.dumps(payload,indent=2));tmp.replace(DEST/"routing_watch.json")
    print(payload,flush=True)


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    with (DEST/".routing_watch.lock").open("a") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        before=None;failures=0
        env=dict(os.environ,OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
        while True:
            current=signature()
            if current!=before:
                state("scoring",current)
                result=subprocess.run([sys.executable,str(HERE/"analysis_quadrant_routing.py")],cwd=ROOT,env=env)
                if result.returncode:
                    failures+=1
                    state("retry",current,repeated_failures=failures,exit_code=result.returncode)
                    if failures>=3:
                        state("failed",current,exit_code=result.returncode)
                        raise SystemExit(result.returncode)
                    time.sleep(12);continue
                failures=0;before=current
                state("waiting",current)
            if len(current)==2*len(SCENES) and all(controls[0] and controls[1] for controls in current.values()):
                state("complete",current);return
            stat=OUT/"status.json"
            if stat.is_file() and json.loads(stat.read_text()).get("phase","").startswith("finished"):
                state("main_queue_finished",current,missing=[f"{f}/{s}" for f in ("quadrant","phase") for s in SCENES if (f,s) not in current]);return
            time.sleep(10)


if __name__=="__main__":main()
