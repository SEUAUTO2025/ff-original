"""Run a study worker with the same CUDA libraries and compiler cache as archived KITTI."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lingbot_dense_refit"))
from evaluate import environment, PYTHON

if __name__ == "__main__":
    name, *args = sys.argv[1:]
    if name not in {"quarter", "verify", "worker", "speed"}:
        raise SystemExit("Choose quarter, verify, worker, or speed")
    os.execve(PYTHON, [str(PYTHON), "-u", str(HERE / (name + ".py")), *args], environment(0))
