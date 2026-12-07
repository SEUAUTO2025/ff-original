"""Run both KITTI comparisons under one selected keyframe policy."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = ROOT / "outputs/lingbot_native_key_pruned"
sys.path.insert(0, str(ROOT / "experiments/lingbot_dense_refit"))
from evaluate import environment, PYTHON, SCORE_PYTHON
from policy import POLICIES
from runner import read, save


def execute(interpreter, script, *args):
    command = [str(interpreter), "-u", str(HERE / script), *map(str, args)]
    print("Running", *command, flush=True)
    subprocess.run(command, cwd=ROOT, env=environment(0), check=True)


def infer(method, scenes, policy):
    calibration = OUTPUT / "calibration" / "long" / policy
    args = [] if method == "native" else ["--spec", calibration / method / "spec.json"]
    execute(PYTHON, "runner.py", "--method", method, "--policy", policy, *args, "--scene", *scenes)


def score(method, policy, short):
    execute(SCORE_PYTHON, "length_score.py", "--long-method", method, "--short-method", short, "--policy", policy)
    result = read(OUTPUT / "length_router" / policy / method / short / "all/summary.json")
    if not result["full_kitti"] or not result["long_key_agreement"]["all_close"]:
        raise RuntimeError(f"{method} keyframe poses differ from the matched native run")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=POLICIES, required=True)
    parser.add_argument("--short-method", choices=("native", "b12", "b14", "b16", "b18"), required=True)
    args = parser.parse_args()
    policy, short = args.policy, args.short_method
    # 04 is the only complete KITTI sequence with at most 320 frames.
    lanes = ["10 02 07 01 05".split(), "03 08 09 06 00".split()]
    decision = dict(long_policy=policy, short_method=short, threshold=1.10)
    decision_path = OUTPUT / "length_router" / policy / f"decision_{short}.json"
    for budget in (18, 20):
        method = f"b{budget}"
        execute(PYTHON, "calibrate.py", "--budget", budget, "--policy", policy, "--domain", "long")
        with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
            tasks = [pool.submit(infer, method, scenes, policy) for scenes in lanes]
            for task in tasks:
                task.result()
        if budget == 18:
            infer("native", lanes[0] + lanes[1], policy)
        result = score(method, policy, short)
        decision[f"{method}_macro_ate_ratio"] = result["macro_ate_ratio"]
        if budget == 18:
            decision["b20_requested"] = bool(result["macro_ate_within_10pct"])
        save(decision_path, decision)
        if not decision["b20_requested"]:
            break


if __name__ == "__main__":
    main()
