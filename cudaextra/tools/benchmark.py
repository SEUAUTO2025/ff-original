"""Exclusive KITTI 00 benchmark. Both timing modes exclude disk I/O.

prepared matches the archived benchmark. online also times all input preparation
inside MetricRelay.step, with DP2 and VGGT-mu inputs built only when needed.
"""
import ctypes as ct
import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from unittest.mock import patch

import cv2
import numpy as np
import torch

from metric_relay import tracker
from metric_relay.data import open_sequence
from metric_relay.experiment import arguments, configure
from metric_relay.metrics import score
from metric_relay.models import load_provider
from metric_relay.pose_fallback import VGGTMuFallback


WARMUP, MEASURED = 64, 1000


def exclusive(uuid):
    pids = subprocess.check_output(['nvidia-smi', '-i', uuid, '--query-compute-apps=pid',
                                    '--format=csv,noheader'], text=True).split()
    if set(pids) - {str(os.getpid())}:
        raise RuntimeError(f'Benchmark requires exclusive GPU access, observed PIDs {pids}')


def sample_gpu(uuid, stop):
    # NVML uses physical GPUs. CUDA_VISIBLE_DEVICES can remap CUDA ordinals.
    nvml = ct.CDLL('libnvidia-ml.so.1')
    handle, memory = ct.c_void_p(), (ct.c_ulonglong * 3)()  # total, free, used
    peak = checks = samples = 0
    if nvml.nvmlInit_v2():
        raise RuntimeError('NVML initialization failed')
    try:
        if nvml.nvmlDeviceGetHandleByUUID(uuid.encode(), ct.byref(handle)):
            raise RuntimeError(f'Cannot map CUDA device {uuid} to NVML')
        while not stop.wait(.005):
            if nvml.nvmlDeviceGetMemoryInfo(handle, memory):
                raise RuntimeError('NVML memory sample failed')
            peak = max(peak, memory[2])
            if samples % 20 == 0:
                count = ct.c_uint()
                rc = nvml.nvmlDeviceGetComputeRunningProcesses_v3(handle, ct.byref(count), None)
                # A count-only query can return NVML_ERROR_INSUFFICIENT_SIZE.
                if rc not in (0, 7) or count.value != 1:
                    raise RuntimeError(f'Exclusive access lost: NVML {rc}, {count.value} processes')
                checks += 1
            samples += 1
    finally:
        nvml.nvmlShutdown()
    if checks == 0:
        raise RuntimeError('Missing NVML samples')
    return dict(device_peak_sampled_mib=peak / 2**20, device_memory_sample_interval_ms=5,
                gpu_process_check_samples=checks, gpu_process_max=1, device_samples=samples)


@contextmanager
def prepare(relay, rgb, k):
    depth, pose = relay.provider, relay.fallback
    frame = depth.prepare(rgb, k)
    image = depth.transform(rgb)
    gray = tracker.gray(frame.rgb)
    # MetricRelay creates prev_rgb and prev_input_K only after the initial step.
    pair = None if relay.prev_gray is None else pose.prepare_inputs(
        relay.prev_rgb, rgb, relay.prev_input_K, k)
    # Only input preparation is moved. Prediction and all geometry stay in step.
    with (patch.object(depth, 'prepare', lambda *_: frame),
          patch.object(depth, 'transform', lambda *_: image),
          patch.object(tracker, 'gray', lambda *_: gray),
          patch.object(pose, 'prepare_inputs', lambda *_: pair)):
        yield


def measure(relay, data, timing, uuid):
    times, actions, poses = [], [], []
    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            for i in range(WARMUP + MEASURED):
                rgb, k = data.frame(i)
                with prepare(relay, rgb, k) if timing == 'prepared' else nullcontext():
                    torch.cuda.synchronize()
                    if i == WARMUP:
                        preheat = dict(warmup_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                                       warmup_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                        torch.cuda.reset_peak_memory_stats()
                        d0, p0 = relay.depth_calls, relay.pose_model_calls
                        monitor = pool.submit(sample_gpu, uuid, stop)
                    start = time.perf_counter()
                    result = relay.step(rgb, k, i)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                if i >= WARMUP:
                    times.append(elapsed)
                    actions.append(result['action'])
                    if monitor.done():
                        monitor.result()
                poses.append(result['pose'])
                del result
                if i % 100 == 0:
                    exclusive(uuid)
            exclusive(uuid)
        finally:
            stop.set()
            relay.close()
    stats = dict(seconds=sum(times), fps=MEASURED / sum(times), input_size=[rgb.shape[1], rgb.shape[0]],
                 peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                 peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                 depth_calls=relay.depth_calls - d0, pose_calls=relay.pose_model_calls - p0,
                 metrics=score(np.asarray(poses)[WARMUP:], data.ground_truth()[WARMUP:])[0],
                 **preheat, **monitor.result())
    return stats, dict(seconds=times, actions=actions, poses=poses)


def main():
    parser = arguments()
    parser.description = __doc__
    parser.add_argument('--timing', choices=('prepared', 'online'), default='prepared')
    parser.add_argument('--graphs-only', action='store_true', help='Control with native weights and both decoder graphs')
    args = parser.parse_args()
    if args.sequences or args.max_frames is not None:
        parser.error('Benchmark uses the first 1064 frames of KITTI 00')
    cfg, key = configure(args)
    policy = tracker.Policy(**cfg['policy'])
    if policy.tracking_backend != 'cuda_aligned' or policy.parallel_refresh:
        parser.error('Expected serial refresh and CUDA aligned tracking')
    data = open_sequence(cfg, '00', WARMUP + MEASURED)
    if len(data) != WARMUP + MEASURED:
        raise ValueError('Incomplete KITTI 00')
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    uuid = 'GPU-' + str(props.uuid).removeprefix('GPU-')
    exclusive(uuid)
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    depth = load_provider(cfg['models'][key], 'cuda')
    pose = VGGTMuFallback(cfg['pose_fallback'], 'cuda')
    control = None
    if args.graphs_only:
        if depth.quantization or pose.quantization:
            parser.error('--graphs-only requires native precision')
        from metric_relay.decoder_graph import capture_decoder
        from metric_relay.pose_graph import capture_pose
        control = dict(depth=capture_decoder(depth.model), pose=capture_pose(pose.model))
    if pose.model.cfg.steps != 12:
        raise ValueError('Expected the original 12 pose iterations')
    relay = tracker.MetricRelay(depth, policy, pose)
    stats, trace = measure(relay, data, args.timing, uuid)
    row = dict(model=key, gpu=props.name, gpu_uuid=uuid, timing=args.timing,
               sequence='00', warmup_frames=WARMUP, measured_frames=MEASURED,
               frame_range=[WARMUP, WARMUP + MEASURED - 1], parameter_count=depth.parameter_count,
               anchor_age=policy.anchor_age, parallel=policy.parallel_refresh,
               tracking_backend=policy.tracking_backend, vggtmu_loop_steps=pose.model.cfg.steps,
               depth_quantization=depth.quantization, pose_quantization=pose.quantization,
               native_graph_control=control, **stats)
    np.savez(args.output / 'timing.npz', **trace)
    (args.output / 'results.json').write_text(json.dumps([row], indent=2, allow_nan=False) + '\n')
    print('RESULT', json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
