"""Run the fixed speed experiment only while GPU 0 is available exclusively."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs/lingbot_key_restore/speed_idle"
sys.path.insert(0, str(HERE.parent / "lingbot_dense_refit"))
from evaluate import gpu_processes, save


def stop(child):
    if child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=4)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def read_pids():
    try:
        return gpu_processes(0)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def write_result(summary):
    groups = {(g["scene"], g["method"]): g for g in summary["groups"]}
    methods = {"native":"原版", "b14":"全程删 14", "b16":"全程删 16", "hybrid":"关键帧删 14、普通帧删 16"}
    lines = ["# KITTI 02、08 独卡速度", "",
             "每条序列先恢复 80 个真实关键帧的历史，再用同一段 128 帧测量完整位姿和深度前向。每种方法正序、逆序各测一次，按总帧数除以总前向时间计算 FPS。", "",
             "| 方法 | 02 FPS | 08 FPS | 两段合计 FPS |", "|---|---:|---:|---:|"]
    for method, label in methods.items():
        entries = [groups[(scene, method)] for scene in ("02","08")]
        total = sum(g["total"]["frames"] for g in entries) / sum(g["total"]["seconds"] for g in entries)
        lines.append(f"| {label} | {entries[0]['total']['fps']:.2f} | {entries[1]['total']['fps']:.2f} | {total:.2f} |")
    lines.extend(["", "GPU 0 在整个测量进程期间每秒采样一次，没有观测到其他计算进程。数值不含图片读取、历史重建或主机到显卡的传输。"])
    tmp = OUT / "result.md.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(OUT / "result.md")


def run_attempt():
    folder = OUT / f"attempt_{time.time_ns()}"
    folder.mkdir()
    cmd = [sys.executable, str(HERE / "launch.py"), "speed", "--output", str(folder / "benchmark")]
    start = time.time()
    samples = 0
    child = None
    with (folder / "worker.log").open("w") as log:
        try:
            child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, cwd=ROOT)
            save(OUT / "status.json", dict(state="measuring", attempt=str(folder),
                                          child=child.pid, started_unix=start))
            while child.poll() is None:
                pids = read_pids()
                foreign = []
                if pids is not None:
                    for pid in pids:
                        try:
                            if os.getpgid(pid) != child.pid:
                                foreign.append(pid)
                        except ProcessLookupError:
                            continue
                samples += 1
                if pids is None or foreign:
                    stop(child)
                    save(folder / "isolation.json", dict(verified=False, samples=samples,
                         external_pids=foreign, monitor_ok=pids is not None))
                    return False
                time.sleep(1)
            if child.returncode:
                raise RuntimeError(f"Benchmark exited {child.returncode}. See {folder}/worker.log")
        finally:
            if child is not None:
                stop(child)
    summary = json.loads((folder / "benchmark/summary.json").read_text())
    if (summary["status"] != "complete" or summary["trials"] != 16 or
            any(g["contention_status"] != "no_external_pid_observed" for g in summary["groups"])):
        save(folder / "isolation.json", dict(verified=False, samples=samples, reason="trial endpoint or coverage check"))
        return False
    record = dict(state="complete", exclusive_gpu=True, samples=samples, started_unix=start,
                  finished_unix=time.time(), attempt=str(folder), summary=str(folder / "benchmark/summary.json"),
                  isolation="System-wide advisory lock and samples of GPU 0 compute PIDs every second; no external process observed.")
    write_result(summary)
    save(folder / "isolation.json", record)
    save(OUT / "status.json", record)
    return True


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    state = OUT / "status.json"
    with (OUT / "watcher.lock").open("a") as single, Path("/tmp/lingbot_research_gpu.lock").open("a") as reservation:
        fcntl.flock(single, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if state.exists() and json.loads(state.read_text()).get("state") == "complete":
            return
        quiet_since = None
        while True:
            pids = read_pids()
            quiet_since = (quiet_since or time.monotonic()) if pids == set() else None
            save(state, dict(state="waiting_for_idle", watcher=os.getpid(), checked_unix=time.time(),
                             observed_compute_pids=sorted(pids) if pids is not None else None))
            if quiet_since is not None and time.monotonic() - quiet_since >= 30:
                try:
                    fcntl.flock(reservation, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    try:
                        if read_pids() == set() and run_attempt():
                            return
                    except Exception as exc:
                        save(state, dict(state="failed", error=str(exc), checked_unix=time.time()))
                        raise
                    finally:
                        fcntl.flock(reservation, fcntl.LOCK_UN)
                    quiet_since = None
            time.sleep(10)


if __name__ == "__main__":
    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    main()
