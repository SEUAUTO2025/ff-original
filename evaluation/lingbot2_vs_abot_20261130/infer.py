"""GPU worker: identical input coverage, full output heads, CUDA-resident timing."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
BASE = Path('/root/autodl-tmp')


def dump(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def sample_local(local, confidence, model):
    """Same source-pixel centers and common RGB FOV for both indoor models."""
    import cv2
    yy, xx = np.mgrid[64:416:4, 4:636:4]
    # align_corners=False resize pixel-center mapping; source is 640x480.
    scale = 504 / 640 if model == 'abot' else 512 / 640
    crop = 49 if model == 'abot' else 48
    mx = ((xx + .5) * scale - .5).astype('float32')
    my = ((yy + .5) * scale - .5 - crop).astype('float32')
    # Nearest correspondence avoids blending geometry across depth discontinuities.
    points = cv2.remap(local.astype('float32'), mx, my, cv2.INTER_NEAREST)
    conf = cv2.remap(confidence.astype('float32'), mx, my, cv2.INTER_NEAREST)
    return points.reshape(-1, 3), conf.reshape(-1), xx.reshape(-1), yy.reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['abot','lingbot2','lingbot2_combo6','lingbot2_kv_sample','lingbot2_prune'], required=True)
    ap.add_argument('--prune-spec', type=Path)
    ap.add_argument('--kv-setting')
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--speed-only', action='store_true')
    args = ap.parse_args()
    m = json.loads(args.manifest.read_text())
    paths = m['images'][:args.limit or None]
    count = len(paths)
    if count < 8: raise ValueError('Need initialization prefix of eight images')
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'inference.json').exists():
        raise FileExistsError('Completed output exists; orchestrator should skip it')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    source_count = m['frames']
    if args.model != 'abot':
        from lingbot_map2 import load_model
        from lingbot_map2.utils.load_fn import uniform_keyframe_ids
        model = load_model(BASE / 'weight/lingbot-map-v2-base-streaming/model_weights.pt',
                           config=BASE / 'weight/lingbot-map-v2-base-streaming/config.json',
                           compile=True, depth=True)
        if args.model == 'lingbot2_prune':
            sys.path.insert(0, str(BASE/'evaluation/lingbot2_pruning_kitti'))
            from variant import install
            install(model,args.prune_spec)
        if args.model == 'lingbot2_combo6':
            sys.path.insert(0, str(BASE / 'evaluation/lingbot2_combo6_three_datasets'))
            from variant import install
            install(model)
        if args.model == 'lingbot2_kv_sample':
            sys.path.insert(0, str(BASE / 'acc-research/experiments/lingbot2_history'))
            from kv_limit import setup, names
            from stream import Stream
            from types import MethodType
            setup(model, args.kv_setting)
            def create_stream(instance, **kwargs):
                if instance._stream is not None:
                    raise RuntimeError('Close active stream')
                instance._stream = Stream(instance, **kwargs)
                return instance._stream
            model.create_stream = MethodType(create_stream, model)
            model.metadata['historical_sampling_recent_tile'] = names()[args.kv_setting]
        persistent = set(uniform_keyframe_ids(source_count, prefix=8))
        model.warmup(paths[:10], output_device='cuda')
        stream = model.create_stream(output_device='cuda')
        meta = dict(model.metadata, persistent_policy='official Uniform320 on full sequence length',
                    persistent_raw_ids=sorted(persistent), input_wh=[512,288])
    else:
        # Original unpruned released model, no loop closure or acceleration-project pruning.
        sys.path.insert(0, str(BASE / 'baseline/ABot-Recon'))
        from abot_recon.config import InferenceConfig
        from abot_recon.model import ReleasedABotReconModel
        from abot_recon.preprocessing import preprocess_image
        wrapper = ReleasedABotReconModel(InferenceConfig(
            checkpoint=BASE / 'ABot-Acceleration/weights/base/abot_recon.safetensors',
            attention_backend='paged', output_points=True, output_confidence=True,
            loop_closure=False, max_frames=22000))
        model = wrapper.network.eval()
        reference = state = None
        meta = dict(input_wh=[504,280], window=12, retained_blocks=36, loop_closure=False,
                    attention='FlashInfer paged', rope2d_backend=os.environ.get('ABOT_RECON_ROPE2D_BACKEND'))
    poses = np.empty((count,4,4), dtype='float32')
    times = np.zeros(count, dtype='float64')
    dense = m['dataset'] == '7scenes' and not args.speed_only
    if dense: (args.output / 'dense').mkdir(exist_ok=True)
    prefix_written = 0
    efficiency = None
    measure_end = min(count,512)
    memory_allocated = memory_reserved = 0
    start_all = time.perf_counter()
    print(args.model, m['dataset'], m['scene'], 'frames=', count, flush=True)
    with torch.inference_mode():
        for index, path in enumerate(paths):
            if args.model == 'abot':
                with Image.open(path) as image:
                    cpu, _ = preprocess_image(image)
                frame = cpu.to('cuda', dtype=torch.bfloat16)[None,None]
                if index == 0:
                    model._ensure_paged_manager(H=280,W=504,dtype=frame.dtype,device=frame.device)
            else:
                frame = model.prepare(path).to('cuda')
            torch.cuda.synchronize()
            if 64 <= index < measure_end:
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            if args.model == 'abot':
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pred = model._forward_frame_paged(frame, frame_idx=index,
                                                     ref_hidden=reference,camera_state=state)
                reference = pred.get('ref_hidden',reference)
                state = pred.get('camera_state',state)
            else:
                pred = stream.online(frame,persistent=index in persistent)
            torch.cuda.synchronize()
            times[index] = time.perf_counter() - start
            if 64 <= index < measure_end:
                memory_allocated = max(memory_allocated, torch.cuda.max_memory_allocated())
                memory_reserved = max(memory_reserved, torch.cuda.max_memory_reserved())
            if pred is not None:
                if args.model == 'abot':
                    camera = pred['camera_poses'].detach().float().cpu().numpy().reshape(-1,4,4)
                else:
                    camera = pred['poses_c2w'].detach().float().cpu().numpy().reshape(-1,4,4)
                n = len(camera)
                first = index + 1 - n
                assert first == prefix_written
                assert np.isfinite(camera).all()
                poses[first:index+1] = camera
                prefix_written = index+1
                if dense:
                    for j in range(n):
                        raw_id = first+j
                        if raw_id % 5: continue
                        if args.model == 'abot':
                            local = pred['local_points'].detach().float().cpu().numpy().reshape(-1,280,504,3)[j]
                            conf = pred['conf'].detach().float().cpu().numpy().reshape(-1,280,504)[j]
                        else:
                            depth = pred['depth'][j].detach().float().cpu().numpy().reshape(288,512)
                            K = pred['intrinsics'][j].detach().float().cpu().numpy()
                            y,x = np.mgrid[:288,:512]
                            local = np.stack([(x-K[0,2])*depth/K[0,0],
                                              (y-K[1,2])*depth/K[1,1],depth],axis=-1)
                            conf = pred['depth_conf'][j].detach().float().cpu().numpy()
                        if not np.isfinite(local).all(): raise ValueError('Nonfinite dense prediction')
                        points,confidence,x,y = sample_local(local,conf,args.model)
                        np.savez_compressed(args.output/'dense'/f'{raw_id:06}.npz',
                                            local_points=points,confidence=confidence,x=x,y=y,
                                            frame=raw_id,pose=poses[raw_id])
            if index + 1 == measure_end and measure_end > 64:
                measured = times[64:measure_end]
                efficiency = dict(frames=int(len(measured)), warmup_frames=64, input_frames=measure_end,
                    fps=float(len(measured)/measured.sum()), latency_p50_ms=float(np.median(measured)*1000),
                    latency_p90_ms=float(np.quantile(measured,.9)*1000),
                    peak_allocated_gib=memory_allocated/2**30,
                    peak_reserved_gib=memory_reserved/2**30,
                    gpu=torch.cuda.get_device_name(),torch=torch.__version__,
                    timing='synchronized CUDA-resident streaming forward; all heads; excludes IO/H2D/D2H/export; frames 64:min(512,N)',
                    source_sequence_frames=source_count)
            if index % 100 == 0 or index+1 == count:
                dump(args.output/'progress.json',dict(frame=index+1,total=count,status='running'))
                print(f'{index+1}/{count}',flush=True)
            # Release frame output before the next input; retain only native streaming state.
            del pred,frame
    if args.model != 'abot': stream.close()
    assert prefix_written == count
    np.save(args.output/'poses_raw.npy',poses)
    np.save(args.output/'forward_seconds.npy',times)
    if efficiency: dump(args.output/'efficiency.json',efficiency)
    dump(args.output/'inference.json',dict(status='complete',model=args.model,dataset=m['dataset'],
        scene=m['scene'],frames=count,source_frames=source_count,speed_only=args.speed_only,
        frame_list_sha256=m['frame_list_sha256'],native=meta,
        run_wall_seconds=time.perf_counter()-start_all,python=sys.executable))
    dump(args.output/'progress.json',dict(frame=count,total=count,status='complete'))


if __name__ == '__main__': main()
