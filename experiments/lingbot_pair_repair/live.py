"""Causal predicted-pose ROI repair, timed from a ready RGB tensor to the dense output.

Set --modes to run individual arms. The common gate uses the densest 128x192
window of missing anchor support. All supported base pixels are kept exactly.
"""
import argparse
from collections import deque
import gc
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/surface_budget'))
from ling_exp import CASES, Regional, Stream, TH, TW, cp, dump, key, load_model, sample, save
from roi import choose_roi

OUT = ROOT / 'outputs/lingbot_pair_repair'
MODES = ('matching', 'key4', 'single', 'pair', 'pair_self', 'previous', 'pair_memory')
MIN_HOLE_FRACTION = .05
CACHE_MIN_CONFIDENCE = .5
MAX_MEMORY_FRAMES = 4


def world_samples(depth, rgb, mask, K, pose):
    """Return source points at their native pixel centers plus observed RGB."""
    v, u = torch.where(mask)
    z = depth[v, u]
    xyz = torch.stack(((u - K[0, 2]) * z / K[0, 0],
                       (v - K[1, 2]) * z / K[1, 1], z))
    return pose[:3, :3] @ xyz + pose[:3, 3:4], rgb[:, v, u]


def render(sources, rgb, K, pose, request):
    """Nearest-depth projected point; reject color-inconsistent fills and protect observed rays."""
    world = torch.cat([p[0] for p in sources], dim=1)
    colors = torch.cat([p[1] for p in sources], dim=1)
    if world.shape[-1] == 0:
        return torch.zeros_like(request, dtype=torch.float32), torch.zeros_like(request)
    camera = pose[:3, :3].T @ (world - pose[:3, 3:4])
    z = camera[2].contiguous().float()
    x = (K[0, 0] * camera[0] / z.clamp_min(1e-6) + K[0, 2]).round().long()
    y = (K[1, 1] * camera[1] / z.clamp_min(1e-6) + K[1, 2]).round().long()
    h, w = request.shape
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (z > 0) & z.isfinite()
    idx = torch.where(valid, y * w + x, h * w)
    src = torch.arange(z.numel(), device=z.device)
    sentinel = torch.iinfo(torch.int64).max
    packed = (z.view(torch.int32).long() << 32) | src
    target = torch.full((h*w + 1,), sentinel, dtype=torch.int64, device=z.device)
    target.scatter_reduce_(0, idx, packed, reduce='amin', include_self=True)
    target = target[:-1].reshape(h, w)
    seen = target != sentinel
    source = torch.where(seen, target & 0xffffffff, 0)
    ok = seen & request & ((rgb - colors[:, source]).abs().mean(0) < .15)
    return z[source], ok


class RepairStream(Regional):
    def __init__(self, base, mode, head):
        super().__init__(base, 'matching')
        self.arm = mode
        self.head = head
        self.previous = None
        self.points = deque(maxlen=MAX_MEMORY_FRAMES)

    @torch.inference_mode()
    def online(self, frame, persistent):
        pred = super().online(frame, persistent)
        self.memory_mask = None
        self.used_previous = False
        if pred is None:
            return pred
        rgb = frame.reshape(3, 288, 512)
        K = pred['intrinsics'][-1].reshape(3, 3).float()
        pose = pred['poses_c2w'][-1].reshape(4, 4).float()
        if not self.tracked:
            self.points.clear()
            self.previous = (rgb, K.clone(), pose.clone())
            return pred
        depth = pred['depth'].reshape(288, 512).float()
        conf = pred['depth_conf'].reshape_as(depth).float()
        support = conf > 0
        if self.arm == 'previous':
            new_source = world_samples(depth, rgb, support, K, pose)
        if self.arm == 'pair_memory' and self.points:
            overlay, present = render(self.points, rgb, K, pose, ~support)
            depth = torch.where(present, overlay, depth)
            conf = torch.where(present, 1., conf)
            self.memory_mask = present
        y, x, frac = choose_roi(conf <= 0)
        if frac >= MIN_HOLE_FRACTION:
            rr = (slice(y, y + TH), slice(x, x + TW))
            self.box = y, x
            if self.arm == 'previous':
                self.needle = torch.zeros_like(support[rr])
                if self.points:
                    overlay, valid = render(self.points, rgb, K, pose, ~support)
                    self.needle = valid[rr]
                    depth = depth.clone()
                    conf = conf.clone()
                    depth[rr] = torch.where(self.needle, overlay[rr], depth[rr])
                    conf[rr] = torch.where(self.needle, 1., conf[rr])
            else:
                source, old_K, old_pose = self.previous
                if self.arm == 'pair_self':
                    source, old_K, old_pose = rgb, K, pose
                # Rigid transform avoids device synchronization in linalg.inv/solve.
                old_from_cur = torch.eye(4, device=rgb.device)
                old_from_cur[:3, :3] = old_pose[:3, :3].T @ pose[:3, :3]
                old_from_cur[:3, 3] = old_pose[:3, :3].T @ (pose[:3, 3] - old_pose[:3, 3])
                if self.arm == 'pair_self':
                    old_from_cur = torch.eye(4, device=rgb.device)
                origin = torch.tensor([[y, x]], device=rgb.device)
                z, cert = self.head(rgb[None], source[None], depth[None, None], (conf > 0)[None, None],
                                    K[None], old_K[None], old_from_cur[None], origin)
                z, cert = z.reshape(TH, TW), cert.reshape(TH, TW)
                self.needle = (conf[rr] <= 0) & torch.isfinite(z) & (z > 0) & torch.isfinite(cert)
                depth = depth.clone()
                conf = conf.clone()
                depth[rr] = torch.where(self.needle, z, depth[rr])
                conf[rr] = torch.where(self.needle, cert.clamp_min(1e-6), conf[rr])
                if self.arm == 'pair_memory':
                    keep = torch.zeros_like(support)
                    keep[rr] = self.needle & (cert >= CACHE_MIN_CONFIDENCE)
                    self.points.append(world_samples(depth, rgb, keep, K, pose))
                self.used_previous = self.arm in ('pair', 'pair_memory')
        if self.arm == 'previous':
            self.points.clear()
            self.points.append(new_source)
        else:
            self.previous = (rgb, K.clone(), pose.clone())
        pred['depth'] = depth.reshape_as(pred['depth'])
        pred['depth_conf'] = conf.reshape_as(pred['depth_conf'])
        return pred


def evaluate(base, head, frames, scene, start, mode, rep):
    output = OUT / 'live' / f'{scene}_{start}'
    output.mkdir(parents=True, exist_ok=True)
    metrics = output / f'{mode}.r{rep}.json'
    if metrics.exists() and (output / f'{mode}.npz').exists():
        return
    gc.collect()
    cv2.setRNGSeed(42)
    torch.manual_seed(42)
    if mode == 'full':
        stream = Stream(base, output_device='cuda')
    elif mode in ('key4', 'matching'):
        stream = Regional(base, 'matching')
    else:
        stream = RepairStream(base, mode, head)
    base._stream = stream
    rows = []
    torch.cuda.reset_peak_memory_stats()
    try:
        for j, image in enumerate(frames):
            raw_id = start + j
            stream.rid = raw_id
            native = (j < 8 or (j - 7) % 4 == 0) if mode == 'key4' else key(j)
            torch.cuda.synchronize()
            begin = time.perf_counter()
            d = stream.online(image, persistent=native)
            torch.cuda.synchronize()
            duration = time.perf_counter() - begin
            if j == 15:
                warm_z = sample(d['depth'][-1])
                warm_pose = cp(d['poses_c2w'][-1])
            if j < 16:
                continue
            roi = np.zeros((288, 512), dtype=bool)
            repaired = np.zeros_like(roi)
            y, x = getattr(stream, 'box', (-1, -1))
            if y >= 0:
                roi[y:y+TH,x:x+TW] = True
                repaired[y:y+TH,x:x+TW] = stream.needle.cpu().numpy()
            mm = getattr(stream, 'memory_mask', None)
            rows.append(dict(ids=raw_id, sec=duration, pose=cp(d['poses_c2w'][-1]), K=cp(d['intrinsics'][-1]),
                             z=sample(d['depth'][-1]), conf=sample(d['depth_conf'][-1]), key=key(j),
                             tracked=getattr(stream, 'tracked', False), anchor_ids=getattr(stream, 'ref', -1), native_key=native,
                             roi=roi[4::8, 4::8], repair=repaired[4::8, 4::8],
                             memory=np.zeros((36,64), bool) if mm is None else mm[4::8,4::8].cpu().numpy()))
    finally:
        stream.close()
    values = {name: np.stack([row[name] for row in rows]) for name in rows[0]}
    if not np.isfinite(values['z']).all() or np.min(values['z']) <= 0:
        raise ValueError('Invalid output depth')
    dst = output / f'{mode}.npz'
    if rep == 0 or not dst.exists():
        save(dst, **values, warm_id=start+15, warm_z=warm_z, warm_pose=warm_pose)
    else:
        with np.load(dst) as first:
            for name in ('ids', 'tracked', 'native_key', 'roi'):
                np.testing.assert_array_equal(first[name], values[name])
            np.testing.assert_allclose(first['pose'], values['pose'], rtol=0, atol=1e-5)
    seconds = values['sec']
    stats = dict(mode=mode, clip=scene, start=start, rep=rep, frames=len(seconds),
                 fps=float(1 / seconds.mean()), p95_ms=float(np.percentile(seconds,95)*1000),
                 roi_calls=int(values['roi'].any((1,2)).sum()), memory_pixels=int(values['memory'].sum()),
                 matched_frames=int(values['tracked'].sum()), fallback_frames=int((~values['tracked'] & ~values['native_key']).sum()),
                 GiB=float(torch.cuda.max_memory_allocated()/2**30), seconds=seconds.tolist())
    dump(metrics, stats)
    print(scene, mode, rep, {k:stats[k] for k in ('fps','p95_ms','roi_calls','memory_pixels')}, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--modes', nargs='+', choices=(*MODES, 'full'), default=list(MODES))
    ap.add_argument('--scenes', nargs='+', choices=[s for s,_ in CASES], default=[s for s,_ in CASES])
    ap.add_argument('--reps', type=int, default=2)
    ap.add_argument('--rep-start', type=int, default=0)
    args = ap.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    wd = ROOT / 'weight/lingbot-map-v2-base-streaming'
    base = load_model(wd/'model_weights.pt', config=wd/'config.json', device='cuda', compile=True, depth=True)
    heads = {}
    for kind in ('single', 'pair'):
        if any(m.startswith(kind) for m in args.modes):
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from model import RepairNet
            head = RepairNet(mode=kind).eval()
            head.load_state_dict(torch.load(OUT / f'{kind}.pt', map_location='cpu', weights_only=True))
            heads[kind] = head.cuda()
    for scene, start in CASES:
        if scene not in args.scenes:
            continue
        archives = [ROOT/'evaluation/lingbot2_vs_abot_20261130/data', ROOT/'outputs/lingbot2_internal_compute/inputs/data']
        manifest = next(p/'7scenes'/scene/'manifest.json' for p in archives if (p/'7scenes'/scene/'manifest.json').is_file())
        paths = json.loads(manifest.read_text())['images'][start:start+96]
        if len(paths) != 96:
            raise ValueError(f'Missing frames for {scene}')
        frames = [base.prepare(p).cuda() for p in paths]
        if scene == args.scenes[0]:
            # CUDA Graphs can capture a new key shape at input 23, after the
            # standard 16-frame prefix. Exercise the full horizon before timing.
            for period in (4, 8):
                disposable = Regional(base, 'matching')
                base._stream = disposable
                try:
                    for j, frame in enumerate(frames):
                        disposable.rid = start + j
                        disposable.online(frame, persistent=j < 8 or (j-7) % period == 0)
                finally:
                    disposable.close()
            torch.cuda.synchronize()
        # Independent streams also have a 16-frame prefix before every window.
        for rep in range(args.rep_start, args.rep_start + args.reps):
            modes = list(args.modes)
            if rep % 2:
                modes.reverse()
            for mode in modes:
                head = heads.get('pair' if mode.startswith('pair') else mode)
                evaluate(base, head, frames, scene, start, mode, rep)


if __name__ == '__main__':
    main()
