"""Evaluate the surface_budget Key4 LingBot strategy on one continuous manifest."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'evaluation/lingbot2_vs_abot_20261130'))
from infer import dump, sample_local

sys.path.insert(0, str(ROOT / 'experiments/surface_budget'))
from ling_exp import Regional, load_model


def export_dense(out, index, j, pred, pose, matched):
    z = pred['depth'][j].detach().float().cpu().numpy().reshape(288, 512)
    K = pred['intrinsics'][j].detach().float().cpu().numpy().reshape(3, 3)
    conf = pred['depth_conf'][j].detach().float().cpu().numpy().reshape(z.shape)
    rows, cols = np.mgrid[:288, :512]
    local = np.stack(((cols - K[0, 2]) * z / K[0, 0],
                      (rows - K[1, 2]) * z / K[1, 1], z), axis=-1)
    points, confidence, x, y = sample_local(local, conf, 'lingbot2')
    if not np.isfinite(points).all() or not np.isfinite(confidence).all():
        raise ValueError(f'Nonfinite geometry at frame {index}')
    # Native DPT confidence is strictly positive. The matching splat sets
    # confidence to zero exactly on holes and still returns filled depth there.
    supported = confidence > 0 if matched else np.ones(confidence.shape, dtype=bool)
    np.savez_compressed(out / 'dense' / f'{index:06}.npz', frame=index, pose=pose,
                        local_points=points, confidence=confidence, x=x, y=y,
                        supported=supported)


def efficiency(seconds, end, allocated, reserved, source_count):
    warmup = 64
    arr = seconds[warmup:end]
    return dict(frames=len(arr), warmup_frames=warmup, input_frames=end,
                fps=float(len(arr) / arr.sum()),
                latency_p50_ms=float(np.quantile(arr, .5) * 1000),
                latency_p90_ms=float(np.quantile(arr, .9) * 1000),
                latency_p95_ms=float(np.quantile(arr, .95) * 1000),
                peak_allocated_gib=allocated / 2**30, peak_reserved_gib=reserved / 2**30,
                gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                timing='synchronized online wall time, including LK/PnP/D2H inside algorithm; excludes external decode, upload and export',
                source_sequence_frames=source_count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--prune-spec', type=Path, help='Fixed pruning layout and correction matrices for Key4 neural frames')
    parser.add_argument('--uniform-history', action='store_true')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    paths = manifest['images'][:args.limit or None]
    count = len(paths)
    if count < 10:
        raise ValueError('Need at least ten frames for native disposable compile warmup')
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    if (out / 'inference.json').exists():
        raise FileExistsError(f'Completed output exists: {out}')
    dense = manifest['dataset'] == '7scenes'
    if dense:
        (out / 'dense').mkdir(exist_ok=True)

    native = np.arange(count) < 8
    native[11::4] = True
    refresh = native.copy()
    commits = native.copy()
    if args.uniform_history:
        from lingbot_map2.utils.load_fn import uniform_keyframe_ids
        from lingbot_map2.aggregator.stream import Stream
        commits[:] = False
        commits[uniform_keyframe_ids(manifest['frames'], prefix=8)] = True
        native = refresh | commits
    tracked = np.zeros(count, dtype=bool)
    ref = np.full(count, -1, dtype=np.int32)
    poses = np.empty((count, 4, 4), dtype=np.float32)
    times = np.empty(count, dtype=np.float64)
    cv2.setNumThreads(2)
    cv2.setRNGSeed(42)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    weights = ROOT / 'weight/lingbot-map-v2-base-streaming'
    # max_frames counts committed frames, not inputs. The extra slot permits
    # transient reads even when all scheduled keyframes have been committed.
    capacity = max(1024, int(commits.sum()) + 1)
    print(f"{manifest['dataset']}/{manifest['scene']}: {count} frames, {int(commits.sum())} commits, capacity={capacity}", flush=True)
    dump(out / 'progress.json', dict(frame=0, total=count, status='loading'))
    model = load_model(weights / 'model_weights.pt', config=weights / 'config.json',
                       device='cuda', compile=True, depth=True, max_frames=capacity)
    stream_type = Regional
    strategy = 'key4_uniform_history' if args.uniform_history else 'key4'
    if args.prune_spec is not None:
        from pruned_key4 import configure
        stream_type = configure(model, args.prune_spec)
        strategy = 'key4_pruned'
    model.warmup(paths[:10], output_device='cuda')
    cv2.setRNGSeed(42)
    torch.manual_seed(42)
    stream = stream_type(model, 'matching')
    model._stream = stream
    written = 0
    window_end = min(count, 512)
    peak_allocated = peak_reserved = 0
    all_allocated = all_reserved = 0
    short_eff = None
    start_all = time.perf_counter()
    print('Streaming', flush=True)
    try:
        with torch.inference_mode():
            for i, path in enumerate(paths):
                frame = model.prepare(path).to(model.device)
                stream.rid = i
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                if args.uniform_history and native[i]:
                    stream.ref = stream.anchor_id
                    stream.tracked = False
                    pred = Stream.online(stream, frame, persistent=bool(commits[i]))
                    stream.tracking_stats['committed'] += int(commits[i])
                    if refresh[i] and pred is not None:
                        stream.anchor_update(model.prepare(frame), pred)
                else:
                    pred = stream.online(frame, persistent=bool(commits[i]))
                torch.cuda.synchronize()
                times[i] = time.perf_counter() - start
                allocated = torch.cuda.max_memory_allocated()
                reserved = torch.cuda.max_memory_reserved()
                all_allocated = max(all_allocated, allocated)
                all_reserved = max(all_reserved, reserved)
                if i >= 64:
                    peak_allocated = max(peak_allocated, allocated)
                    peak_reserved = max(peak_reserved, reserved)
                if i + 1 == window_end and window_end > 64:
                    short_eff = efficiency(times, window_end, peak_allocated, peak_reserved, manifest['frames'])
                tracked[i] = stream.tracked
                ref[i] = stream.ref
                if pred is not None:
                    cameras = pred['poses_c2w'].detach().float().cpu().numpy().reshape(-1, 4, 4)
                    first = i + 1 - len(cameras)
                    if first != written or not np.isfinite(cameras).all():
                        raise RuntimeError(f'Invalid pose coverage [{first}, {i}] after {written} frames')
                    poses[first:i+1] = cameras
                    written = i + 1
                    if dense:
                        for j, raw in enumerate(range(first, written)):
                            if raw % 5 == 0:
                                export_dense(out, raw, j, pred, poses[raw], tracked[raw])
                del frame, pred
                if i == 0 or (i + 1) % 100 == 0 or i + 1 == count:
                    dump(out / 'progress.json', dict(frame=i+1, total=count, status='running',
                         matched=stream.tracking_stats['tracked'], fallbacks=stream.tracking_stats['failures']))
                    print(f"{i+1}/{count} matched={stream.tracking_stats['tracked']} fallback={stream.tracking_stats['failures']}", flush=True)
    finally:
        stream.close()
    fallback = ~native & ~tracked
    stats = stream.tracking_stats
    if (written != count or stats['committed'] != int(commits.sum())
            or stats['tracked'] != int(tracked.sum()) or stats['failures'] != int(fallback.sum())):
        raise RuntimeError('Pose coverage or Key4 accounting mismatch')
    np.save(out / 'poses_raw.npy', poses)
    np.save(out / 'forward_seconds.npy', times)
    np.savez_compressed(out / 'routing.npz', scheduled=native, tracked=tracked,
                        fallback=fallback, anchor_ids=ref, committed=commits, scheduled_refresh=refresh)
    if short_eff is not None:
        full_eff = efficiency(times, count, peak_allocated, peak_reserved, manifest['frames'])
        short_eff.update(full_sequence_fps_after_warmup=full_eff['fps'],
                         full_sequence_peak_allocated_gib=all_allocated / 2**30,
                         full_sequence_peak_reserved_gib=all_reserved / 2**30)
        dump(out / 'efficiency.json', short_eff)
        dump(out / 'efficiency_full.json', full_eff)
    if stream.frame_count != int(commits.sum()):
        raise RuntimeError('Scheduled frame count disagrees with the committed backbone state')
    dump(out / 'inference.json', dict(status='complete', model='lingbot2', strategy=strategy, dataset=manifest['dataset'],
         scene=manifest['scene'], frames=count, source_frames=manifest['frames'], partial=count != manifest['frames'],
         speed_only=False, matched=stats['tracked'], fallback=stats['failures'],
         scheduled=int(native.sum()), native_forwards=int(native.sum()+fallback.sum()),
         frame_list_sha256=manifest['frame_list_sha256'], run_wall_seconds=time.perf_counter()-start_all,
         native=dict(model.metadata, strategy=f'surface_budget {strategy}', prefix=8, interval=4, window=64,
                     input_wh=[512, 288], committed_frames=int(commits.sum()), tracking_stats=stats,
                     fallback='Native read-only forward; updates matching anchor and leaves the native cache and regular key schedule intact.',
                     dense='Matched frames retain the original filled depth; supported marks projected pixels before filling.'),
         python=sys.executable))
    dump(out / 'progress.json', dict(frame=count, total=count, status='complete',
         matched=stats['tracked'], fallbacks=stats['failures']))


if __name__ == '__main__':
    main()
