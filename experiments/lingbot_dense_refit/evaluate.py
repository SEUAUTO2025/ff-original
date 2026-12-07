"""Full-sequence KITTI evaluation of fixed-layout, all-frame b16 compensation.

Uses exactly the original infer.py and score.py. No short-clip reset, changed
keyframe schedule, missing heads, or cached-activation latency is substituted.
This orchestration script starts a GPU worker only when invoked without
--prepare-only or --score-only. Default pilot sequences are complete 04 and 07.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/root/autodl-tmp')
HERE = Path(__file__).resolve().parent
BASE = ROOT/'evaluation/lingbot2_vs_abot_20261130'
ARCHIVE = ROOT/'outputs/lingbot2_pruning_limit_resume'
BASE_SPEC = ARCHIVE/'specs/b16_01-01_05-10_12-12_typed_rollout_dense_v1.json'
PYTHON = ROOT/'env/lingbot-map2/bin/python'
SCORE_PYTHON = ROOT/'env/abot-recon/bin/python'


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def check_spec(path):
    spec = read(path)
    original = read(BASE_SPEC)
    for key in ('blocks', 'cuts', 'kind'):
        if spec.get(key) != original[key]:
            raise ValueError(f'{key} differs from the fixed b16 pruning layout')
    if len(spec.get('maps', [])) != 3:
        raise ValueError('Expected exactly three maps, one for each fixed segment')
    identities = [dict(path=str(Path(p).resolve()), sha256=sha(p)) for p in spec['maps']]
    # This experiment isolates the added 12--12 segment: the first two maps
    # must remain byte-identical to the known dense-rollout b16 reference.
    for i in (0, 1):
        if identities[i]['sha256'] != sha(original['maps'][i]):
            raise ValueError(f'Map {i} changed; only the last 12--12 correction is in scope')
    if 'history_correction' in spec:
        raise ValueError('History-mode changes are outside this fixed full-frame protocol')
    return spec, identities


def environment(gpu):
    env = os.environ.copy()
    cuda = ROOT/'env/lingbot-map2'
    env.update(CUDA_HOME=str(cuda), CUDA_VISIBLE_DEVICES=str(gpu),
               PYTHONPATH=str(ROOT/'baseline/lingbot-map-v2'),
               MAX_JOBS='4', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4',
               TORCHINDUCTOR_COMPILE_THREADS='4', TORCH_CUDA_ARCH_LIST='12.0', FLASHINFER_CUDA_ARCH_LIST='12.0',
               TORCHINDUCTOR_CACHE_DIR=str(ROOT/'.cache/lingbot-map2/torchinductor'),
               TRITON_CACHE_DIR=str(ROOT/'.cache/lingbot-map2/triton'),
               FLASHINFER_WORKSPACE_BASE=str(ROOT/'.cache/lingbot-map2'),
               CUDA_CACHE_PATH=str(ROOT/'.cache/lingbot-map2/cuda'))
    for variable, prefix in (
        ('PATH', cuda/'bin'), ('CPATH', cuda/'targets/x86_64-linux/include'),
        ('LIBRARY_PATH', cuda/'targets/x86_64-linux/lib'), ('LD_LIBRARY_PATH', cuda/'targets/x86_64-linux/lib'),
    ):
        env[variable] = str(prefix) + (':'+env[variable] if env.get(variable) else '')
    return env


def records_for(sequences, all_sequences=False):
    records = {r['scene']: r for r in read(BASE/'manifest.json') if r['dataset'] == 'kitti'}
    chosen = sorted(records) if all_sequences else [str(s).zfill(2) for s in sequences]
    if len(set(chosen)) != len(chosen) or any(s not in records for s in chosen):
        raise ValueError('Sequences must be unique KITTI IDs 00 through 10')
    return [records[s] for s in chosen]


def validate_result(folder, record, spec):
    info = read(folder/'inference.json')
    native = read(BASE/'results/kitti'/record['scene']/'lingbot2/inference.json')
    if (info['status'] != 'complete' or info['speed_only'] or info['frames'] != record['frames']
            or info['source_frames'] != record['frames'] or info['frame_list_sha256'] != record['frame_list_sha256']):
        raise ValueError(f'{folder}: incomplete or mismatched full-sequence coverage')
    for key in ('persistent_raw_ids', 'persistent_policy', 'checkpoint_sha256', 'input_wh', 'precision'):
        if info['native'].get(key) != native['native'].get(key):
            raise ValueError(f'{folder}: native protocol differs at {key}')
    if info['native'].get('pruning_spec') != spec:
        raise ValueError(f'{folder}: pruning specification differs')
    if info['native']['checkpoint_config']['sliding_window'] != 64 or not info['native']['depth_enabled']:
        raise ValueError(f'{folder}: expected 64-keyframe window and all dense heads')


def gpu_processes(gpu):
    """Fail closed: inability to inspect occupancy cannot certify isolation."""
    result = subprocess.run(['nvidia-smi', '-i', str(gpu), '--query-compute-apps=pid',
                             '--format=csv,noheader,nounits'], text=True, capture_output=True, check=True)
    pids = set()
    for line in result.stdout.splitlines():
        if line.strip():
            pids.add(int(line.strip()))
    return pids


def run_inference(plan, folder, protocol_path, maps, args, env):
    isolated = args.isolated_speed
    execution = dict(concurrent_quality=True, isolation_verified=False, gpu=args.gpu,
                     protocol_sha256=sha(protocol_path), maps=maps, started_unix=time.time())
    save(folder/'execution.json', execution)
    lock = None
    try:
        if isolated:
            lock = open('/tmp/lingbot_research_gpu.lock', 'a')
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError('Isolated speed unavailable: another research job holds the GPU lock') from exc
            occupied = gpu_processes(args.gpu)
            if occupied:
                raise RuntimeError(f'Isolated speed unavailable: GPU {args.gpu} has existing compute PIDs {sorted(occupied)}')
        foreign = set()
        with (folder/'worker.log').open('a', buffering=1) as log:
            process = subprocess.Popen(plan['inference'], env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            while process.poll() is None:
                if isolated:
                    try:
                        foreign.update(gpu_processes(args.gpu)-{process.pid})
                    except (OSError, ValueError, subprocess.SubprocessError):
                        execution['gpu_occupancy_monitor_failed'] = True
                time.sleep(1)
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, plan['inference'])
        verified = isolated and not foreign and not execution.get('gpu_occupancy_monitor_failed')
        execution.update(concurrent_quality=not verified, isolation_verified=verified,
                         observed_foreign_gpu_pids=sorted(foreign), finished_unix=time.time(),
                         isolation_monitor='shared advisory GPU lock; nvidia-smi compute PIDs every second' if isolated else 'Quality-only: no isolation asserted')
        save(folder/'execution.json', execution)
    finally:
        if lock is not None:
            lock.close()


def refresh_report(output):
    # Report scans the full fixed sequence universe. A process completing only
    # one shard never overwrites the table with just its own scene subset.
    subprocess.run([str(SCORE_PYTHON), str(HERE/'report.py'), '--output', str(output), '--all'], check=True, cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, help='Required for inference/scoring; not for --report-only')
    parser.add_argument('--output', required=True, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--sequences', nargs='+', default=['04', '07'])
    group.add_argument('--all', action='store_true', help='All eleven COMPLETE KITTI sequences')
    parser.add_argument('--gpu', default='0')
    speed = parser.add_mutually_exclusive_group()
    speed.add_argument('--quality-concurrent', action='store_true',
                       help='Quality-only (the default); never treat these timings as acceleration')
    speed.add_argument('--isolated-speed', action='store_true',
                       help='Require free GPU and shared GPU lock; monitor other compute PIDs throughout')
    parser.add_argument('--prepare-only', action='store_true', help='Validate inputs and print commands without starting workers')
    parser.add_argument('--score-only', action='store_true', help='Only score existing complete predictions on CPU')
    parser.add_argument('--no-report', action='store_true', help='Workers may skip intermediate report and use one final --report-only --all')
    parser.add_argument('--report-only', action='store_true', help='CPU-only unified report of all completed sequences')
    args = parser.parse_args()
    if args.report_only:
        args.output.mkdir(parents=True, exist_ok=True)
        refresh_report(args.output)
        return
    if args.spec is None:
        parser.error('--spec is required unless --report-only is used')
    spec, map_identities = check_spec(args.spec)
    records = records_for(args.sequences, args.all)
    protocol = dict(
        scope='All-frame fixed b16 pruning, including initialization and committed keyframes',
        spec=spec, maps=map_identities,
        base_spec=str(BASE_SPEC), base_spec_sha256=sha(BASE_SPEC),
        inference_source_sha256=sha(BASE/'infer.py'),
        variant_source_sha256=sha(ROOT/'evaluation/lingbot2_pruning_kitti/variant.py'),
        stream_source_sha256=sha(ROOT/'acc-research/experiments/lingbot2_training_free/campaign_stream.py'),
        scoring_source_sha256=sha(BASE/'score.py'),
        input_wh=[512,288], scale_frames=8, sliding_window=64,
        keyframes='Official Uniform320 computed on each COMPLETE sequence',
        outputs='Native Camera4, DPT depth and confidence on every frame; KITTI scores pose only',
        scoring='Existing scorer: one full-sequence Sim(3), ATE RMSE and adjacent RPE translation/rotation RMSE',
        speed='Isolated KITTI 10 whole-sequence N/sum(forward_seconds) matches old pruning table; first64-excluded efficiency reported separately',
        timing_excludes=['image decode','preprocessing','H2D','D2H','output export','loading','initial compile'],
        model_selection='Do not select checkpoint or tune training using these test scores',
    )
    plans = []
    for record in records:
        scene = record['scene']
        manifest = BASE/'data/kitti'/scene/'manifest.json'
        folder = args.output/'results'/scene
        plans.append(dict(scene=scene, frames=record['frames'], manifest=str(manifest), output=str(folder),
                          inference=[str(PYTHON), '-u', str(BASE/'infer.py'), '--model', 'lingbot2_prune',
                                     '--prune-spec', str(args.spec.resolve()), '--manifest', str(manifest), '--output', str(folder)],
                          score=[str(SCORE_PYTHON), str(BASE/'score.py'), '--manifest', str(manifest), '--output', str(folder)]))
    if args.prepare_only:
        print(json.dumps(dict(protocol=protocol, gpu=args.gpu, quality_concurrent=not args.isolated_speed, plans=plans), indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output/'protocol.json'
    with (args.output/'.protocol.lock').open('a') as shared:
        fcntl.flock(shared, fcntl.LOCK_EX)
        if protocol_path.exists() and read(protocol_path) != protocol:
            raise ValueError('Output directory uses a different protocol or changed map/source hashes')
        if not protocol_path.exists():
            save(protocol_path, protocol)
    save(args.output/'requests'/f'{time.time_ns()}_{os.getpid()}.json',
         dict(sequences=[r['scene'] for r in records], gpu=args.gpu,
              quality_concurrent=not args.isolated_speed, requested_unix=time.time()))
    env = environment(args.gpu)
    for record, plan in zip(records, plans):
        folder = Path(plan['output'])
        folder.mkdir(parents=True, exist_ok=True)
        with (folder/'.sequence.lock').open('a') as sequence_lock:
            try:
                fcntl.flock(sequence_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f'Sequence {record["scene"]} is already owned by another worker') from exc
            if not (folder/'inference.json').exists():
                if args.score_only:
                    raise FileNotFoundError(f'No completed inference: {folder}')
                print(f"Full KITTI {record['scene']}: {record['frames']} frames", flush=True)
                run_inference(plan, folder, protocol_path, map_identities, args, env)
            validate_result(folder, record, spec)
            if not (folder/'metrics.json').exists():
                with (folder/'score.log').open('a', buffering=1) as log:
                    subprocess.run(plan['score'], env={**os.environ, 'OPENBLAS_NUM_THREADS':'2', 'OMP_NUM_THREADS':'2'},
                                   cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        if not args.no_report:
            refresh_report(args.output)


if __name__ == '__main__':
    main()
