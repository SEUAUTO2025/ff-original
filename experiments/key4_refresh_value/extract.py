"""Counterfactual Key4 read-only refresh pairs, with the real uniform commit cache.

The native forward on a read-only frame cannot mutate the committed neural state.
We therefore compute it once per candidate anchor; track success, pose and dense
output for (anchor, query) depend only on that pair. A true failed attempt uses
the target native result and reanchors at the target. No GT enters inference.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from collections import deque

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/surface_budget'))
from ling_exp import Regional, load_model
from tracking import grayscale, splat, tensor
from lingbot_map2.aggregator.stream import Stream
from lingbot_map2.utils.load_fn import uniform_keyframe_ids


@torch.inference_mode()
def run(args, model=None):
    if args.output.exists():
        raise FileExistsError(args.output)
    m = json.loads(args.manifest.read_text())
    n, G = args.length, args.gap
    start, stop = args.start, args.start + n
    if not (start >= 7 and n > 1 and stop <= int(m['frames']) and G >= 1):
        raise ValueError((start, n, G, m['frames']))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ids = np.arange(start, stop)
    paths = m['images']
    assert len(paths) == m['frames']
    commit_set = set(uniform_keyframe_ids(len(paths), prefix=8))
    commit = np.array([i in commit_set for i in ids], dtype=bool)
    regular = (ids < 8) | ((ids >= 11) & ((ids - 11) % 4 == 0))
    native_pose = np.full((n,4,4), np.nan, np.float32)
    ok = np.zeros((n,G+1), dtype=bool)
    match_pose = np.full((*ok.shape,4,4), np.nan, np.float32)
    depth_rel = np.full(ok.shape, np.nan, np.float32)
    coverage = np.full(ok.shape, np.nan, np.float32)
    cv2.setNumThreads(2)
    cv2.setRNGSeed(42)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    w = ROOT/'weight/lingbot-map-v2-base-streaming'
    if model is None:
        model = load_model(w/'model_weights.pt', config=w/'config.json', device='cuda',
                           compile=not args.eager, depth=True, max_frames=1024)
        if not args.eager:
            model.warmup(paths[:10], output_device='cuda')
    cv2.setRNGSeed(42)
    torch.manual_seed(42)
    stream = Regional(model, 'matching')
    model._stream = stream
    candidates = deque(maxlen=G)
    try:
        for i in range(stop):
            persistent = i in commit_set
            if i < start and not persistent:
                continue
            frame = model.prepare(paths[i]).to(model.device)
            pred = Stream.online(stream, frame, persistent=persistent)
            if i < start:
                continue
            stream.rid = i
            stream.anchor_update(model.prepare(frame), pred)
            anchor = stream.anchor
            j = i-start
            native_pose[j] = anchor['c2w'].reshape(4,4)
            ok[j,0],match_pose[j,0],depth_rel[j,0],coverage[j,0] = True,native_pose[j],0.,1.
            # Use the release Key4 robust LK/PnP estimator and the same GPU
            # z-buffer, support threshold and filled-depth output; no replacement
            # approximations. A scheduled commit-only frame never uses these
            # pairs in the replay but may itself be promoted to a refresh.
            gray = anchor['gray']
            z = anchor['depth']
            for old_id, a in candidates:
                age = i-old_id
                try:
                    T = stream.estimate(a['gray'], gray, a['corners'], a['xyz'], a['k'])
                except cv2.error:
                    T = None
                if T is None:
                    coverage[j,age] = 0.
                    continue
                h, wid = gray.shape
                dep, _, cov = splat(a['point'], a['conf'], a['K'], h, wid,
                                    tensor(T, stream.output_device), a['depth'])
                coverage[j,age] = cov
                if cov < .80:
                    continue
                ok[j,age] = True
                match_pose[j,age] = a['c2w'] @ np.linalg.inv(T)
                depth_rel[j,age] = float(((dep-z).abs()/z.clamp_min(1e-6)).mean().item())
            candidates.append((i,anchor))
            if (j+1)%16 == 0 or j+1 == n:
                print(f"{m['dataset']}/{m['scene']} {start}: {j+1}/{n}", flush=True)
            del pred
    finally:
        stream.close()
    if not np.isfinite(native_pose).all():
        raise ValueError('Invalid native pose.')
    if not (np.isfinite(match_pose[ok]).all() and np.isfinite(depth_rel[ok]).all()):
        raise ValueError('Invalid accepted pair.')
    gt = np.load(m['gt'])
    if gt.shape != (len(paths),4,4):
        raise ValueError(f'gt pose shape {gt.shape}, expected {(len(paths),4,4)}')
    temp = args.output.with_suffix('.partial.npz')
    np.savez_compressed(temp, ids=ids, commit=commit, regular=regular, native_pose=native_pose,
        gt_pose=gt[ids], ok=ok, coverage=coverage, match_pose=match_pose, depth_rel=depth_rel,
        dataset=m['dataset'], scene=m['scene'], source_frames=len(paths), gap=G,
        frame_list_sha256=m['frame_list_sha256'], compiled=not args.eager,
        reference='LingBot native; exact original history commits; initial anchor forced at first clip frame')
    os.replace(temp,args.output)


    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--start', type=int, default=8, help='Absolute first shared anchor (>=7).')
    p.add_argument('--length', type=int, default=96)
    p.add_argument('--gap', type=int, default=12)
    p.add_argument('--eager', action='store_true')
    p.add_argument('--batch-plan', type=Path, help='Resume explicit JSON queue in one model process')
    args = p.parse_args()

    # One-time handover for an already running shell loop: its next scheduled
    # worker owns the remaining queue. Never signal a running CUDA process.
    marker = ROOT/'outputs/key4_refresh_value/queue_transition.json'
    handover=False
    if args.batch_plan is None and marker.exists():
        msg=json.loads(marker.read_text())
        if os.getppid()==msg['owner_shell_pid'] and args.output and str(args.output) in msg['outputs']:
            args.batch_plan=Path(msg['plan'])
            handover=True
    if args.batch_plan is None:
        if args.manifest is None or args.output is None:
            p.error('Need --manifest and --output, or --batch-plan')
        return run(args)
    jobs=json.loads(args.batch_plan.read_text())['jobs']
    if not jobs:raise ValueError('Empty queue')
    if handover:
        if not any(Path(x['output'])==args.output and Path(x['manifest'])==args.manifest and
                (x['start'],x['length'],x['gap'])==(args.start,args.length,args.gap) for x in jobs):
            raise ValueError('Handover arguments not in original queue')
        marker.unlink()
    model=None
    from datetime import datetime
    for j in jobs:
        clip=argparse.Namespace(**j,eager=args.eager)
        clip.manifest,clip.output=Path(clip.manifest),Path(clip.output)
        if clip.output.is_file() and clip.output.stat().st_size:continue
        print(f"{datetime.now().isoformat(timespec='seconds')} BATCH_START {clip.manifest.parent} {clip.start}, reuse_model={model is not None}",flush=True)
        model=run(clip,model)
        assert model._stream is None
    print('PERSISTENT_QUEUE_DONE',flush=True)


if __name__=='__main__':
    main()
