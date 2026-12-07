"""Run the paired Key4 evaluations on GPU 0 and score each completed sequence."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / 'evaluation/lingbot2_vs_abot_20261130'
OUT = ROOT / 'outputs/key4_full_20261204'
SCORER = '/root/miniconda3/envs/abot-lite/bin/python'
RUNNERS = {'abot': HERE / 'run_abot.sh', 'lingbot2': HERE / 'run_ling.sh'}


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def read(path):
    return json.loads(path.read_text())


def write(path, val):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(val, indent=2) + '\n')
    temp.replace(path)


def ordered_sequences():
    records = read(BASE / 'manifest.json')
    # Show one paired result from each benchmark before finishing the remaining runs.
    early = [('kitti', '04'), ('7scenes', 'stairs'), ('vbr', 'colosseo_train0_processed_aligned')]
    datasets = ['kitti', '7scenes', 'vbr']
    def priority(row):
        key = (row['dataset'], row['scene'])
        if key in early:
            return 0, early.index(key), 0
        return 1, datasets.index(key[0]), row['frames']
    return sorted(records, key=priority)


def run():
    (OUT / 'logs').mkdir(parents=True, exist_ok=True)
    lock = (OUT / '.queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    records = ordered_sequences()
    excluded = set(read(OUT/'excluded_jobs.json')) if (OUT/'excluded_jobs.json').exists() else set()
    total = sum(f"{row['dataset']}/{row['scene']}/{model}" not in excluded
                for row in records for model in RUNNERS)
    errors = []
    done = 0
    start = utc()
    def status(phase, **details):
        write(OUT / 'status.json', dict(phase=phase, started=start, updated=utc(),
              completed=done, total=total, failed=len(errors), failures=errors, **details))

    def report():
        with (OUT / 'logs/report.log').open('a') as file:
            subprocess.run([SCORER, '-u', str(HERE/'report.py')], cwd=ROOT, stdout=file,
                           stderr=subprocess.STDOUT, check=True)

    for row in records:
        ds, scene, n = row['dataset'], row['scene'], row['frames']
        manifest = BASE / 'data' / ds / scene / 'manifest.json'
        for model, runner in RUNNERS.items():
            key = f'{ds}/{scene}/{model}'
            if key in excluded:
                continue
            folder = OUT / 'results' / key
            folder.mkdir(exist_ok=True, parents=True)
            log = OUT / 'logs' / f'{ds}_{scene}_{model}.log'
            details = dict(current=key, frames=n, progress_file=str(folder/'progress.json'), log=str(log))
            error = None
            if (folder/'queue_scored.json').exists():
                done += 1
                continue
            for attempt in range(1, 3):
                try:
                    with log.open('a', buffering=1) as f:
                        def step(stage, argv):
                            status(stage, attempt=attempt, **details)
                            msg=f'{utc()} {stage} {key} (attempt {attempt})'
                            print(msg, flush=True)
                            print(msg, file=f, flush=True)
                            subprocess.run(argv, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)
                        args = ['--manifest', str(manifest), '--output', str(folder)]
                        if not (folder/'inference.json').exists():
                            step('inference', ['bash', str(runner), *args])
                        inf = read(folder/'inference.json')
                        if (inf['frames'] != n or inf['frame_list_sha256'] != row['frame_list_sha256']
                                or inf['status'] != 'complete' or inf.get('speed_only')):
                            raise RuntimeError('Sequence coverage or manifest mismatch')
                        step('scoring', [SCORER, '-u', str(HERE/'score_sequence.py'), *args])
                        metrics = read(folder/'metrics.json')
                        if metrics['frames'] != n or metrics['status'] != 'complete' or not metrics.get('pose'):
                            raise RuntimeError('Scoring results incomplete')
                        if ds == '7scenes' and 'geometry_sim3_icp' not in metrics['dense']:
                            raise RuntimeError('Missing 7Scenes cloud evaluation')
                        write(folder/'queue_scored.json', dict(completed=utc(),frames=n))
                    error = None
                    break
                except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
                    error = str(exc)
                    with log.open('a') as f:
                        print(f'{utc()} {error}', file=f)
            if error is not None:
                errors.append(dict(job=key, error=error, log=str(log)))
            else:
                done += 1
                if (HERE/'report.py').is_file():
                    try:
                        report()
                    except subprocess.CalledProcessError as exc:
                        print(f'{utc()} intermediate report will retry on next job: {exc}', flush=True)
            status('between_jobs')
    try:
        report()
    except (OSError, subprocess.CalledProcessError) as exc:
        errors.append(dict(job='report',error=str(exc),log=str(OUT/'logs/report.log')))
    status('complete' if not errors else 'finished_with_errors')
    return bool(errors)


if __name__ == '__main__':
    os.environ.update(CUDA_VISIBLE_DEVICES='0', OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='4',
                      MKL_NUM_THREADS='2', MPLBACKEND='Agg')
    raise SystemExit(run())
