"""Collect causal teacher supervision without modifying the native repository.

This instrumented eager run is NOT a speed benchmark. Only committed frames
provide memory; current-frame DPT features are never saved as student inputs.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'baseline/lingbot-map-v2'))
from lingbot_map2 import load_model


def tensor_hash(t):
    return hashlib.sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def prediction_hash(pred):
    return {k: tensor_hash(pred[k]) for k in ('poses_c2w', 'intrinsics', 'depth', 'depth_conf')}


def state_hash(stream):
    """Hash only visible persistent storage, excluding transactional free pages."""
    cache = stream._paged
    pages = [page for _, page in cache.active]
    banks = []
    for layer in cache.pool:
        patch = tensor_hash(layer[pages])
        special = layer[cache.patch_pages:].permute(1, 0, 2, 3, 4).flatten(1, 2)
        banks.append((patch, tensor_hash(special[:, :cache.count * cache.special])))
    camera = [{k: tensor_hash(v) for k, v in sorted(bank.items())} for bank in stream._camera]
    return dict(clock=stream._count, count=cache.count, active=list(cache.active),
                free=list(cache.free), pending=cache.pending, banks=banks, camera=camera)


class Capture:
    def __init__(self, model):
        self.model = model
        self.encoder = None
        self.taps = None
        self.keep_taps = False
        agg = model._native.aggregator
        self.original_embed = agg.embed
        def embed(*args, **kwargs):
            result = self.original_embed(*args, **kwargs)
            self.encoder = result[0][..., 5:, :].detach().to('cpu', dtype=torch.bfloat16).clone()
            return result
        agg.embed = embed
        def capture_head(module, args, kwargs):
            if self.keep_taps:
                self.taps = torch.stack([x.detach().to('cpu', dtype=torch.float16).clone()
                                         for x in args[0]], dim=2).squeeze(0)
        self.hook = model._native.depth_head.register_forward_pre_hook(capture_head, with_kwargs=True)

    def close(self):
        self.hook.remove()
        self.model._native.aggregator.embed = self.original_embed


def make_protocol(args):
    base = ROOT / 'datasets/arkitscenes_calibration/prepared_pruning'
    scenes = []
    for fold, split, count in [('Training', 'train', args.train_scenes),
                               ('Validation', 'validation', args.val_scenes)]:
        candidates = sorted((base / fold).glob('*/sequence.json'))
        if len(candidates) < count:
            raise ValueError('Not enough distinct scenes')
        for path in candidates[:count]:
            info = json.loads(path.read_text())
            images = info['images'][args.start:args.start + args.frames]
            if len(images) != args.frames or not all(Path(p).is_file() for p in images):
                raise ValueError(f'Missing input images: {path}')
            scenes.append(dict(scene=path.parent.name, visit_id=str(info['visit_id']),
                               split=split, manifest=str(path), images=images,
                               source_start=args.start))
    visits = [s['visit_id'] for s in scenes]
    if len(set(visits)) != len(visits):
        raise ValueError('Train/validation must have distinct physical visits')
    return dict(schema_version=1, frames=args.frames, prefix=8, key_interval=args.key_interval,
                key_ids=[i for i in range(args.frames) if i < 8 or (i - 8) % args.key_interval == 0],
                scenes=scenes, purpose='teacher-fidelity feasibility, not GT or speed evaluation',
                resolution=[288, 512], taps=[4, 11, 17, 23])


def collect_scene(model, cap, scene, protocol, out, audit=False):
    path = out / f"{scene['split']}_{scene['scene']}.pt"
    if path.exists():
        old = torch.load(path, weights_only=True, mmap=True)
        if old['images'] != scene['images'] or old['key_ids'].tolist() != protocol['key_ids']:
            raise ValueError(f'Existing cache has different protocol: {path}')
        if old['metadata']['teacher']['checkpoint_sha256'] != model.metadata['checkpoint_sha256']:
            raise ValueError(f'Existing cache has different teacher: {path}')
        if audit and not old['metadata'].get('audits', {}).get('skip_all_ordinary_final_state_exact'):
            raise ValueError('Existing cache lacks requested state audit; collect into a new output directory')
        print('reuse', path.name, flush=True)
        return
    keys = set(protocol['key_ids'])
    encoder, depth, confidence, poses, intrinsics, memory = [], [], [], [], [], []
    expected_keys = {}
    audit_info = {}
    start = time.time()
    with model.create_stream(output_device='cuda') as stream:
        checked_read = False
        for i, image in enumerate(scene['images']):
            key = i in keys
            cap.keep_taps = key
            before = state_hash(stream) if audit and not key and not checked_read else None
            pred = stream.online(image, persistent=key)
            if pred is None:
                continue
            encoder.append(cap.encoder.reshape(-1, 576, 1024))
            depth.append(pred['depth'].detach().reshape(-1, 288, 512).half().cpu())
            confidence.append(pred['depth_conf'].detach().reshape(-1, 288, 512).half().cpu())
            poses.append(pred['poses_c2w'].detach().reshape(-1, 4, 4).float().cpu())
            intrinsics.append(pred['intrinsics'].detach().reshape(-1, 3, 3).float().cpu())
            if key:
                memory.append(cap.taps)
                if audit:
                    expected_keys[i] = prediction_hash(pred)
            if before is not None:
                if state_hash(stream) != before:
                    raise RuntimeError('Ordinary read changed persistent state')
                original = prediction_hash(pred)
                replay = stream.online(image, persistent=False)
                if prediction_hash(replay) != original or state_hash(stream) != before:
                    raise RuntimeError('Read replay/state audit failed')
                checked_read = True
                audit_info['read_replay_exact'] = True
                audit_info['committed_kv_camera_clock_unchanged'] = True
            if i % 16 == 15:
                print(scene['split'], scene['scene'], i + 1, '/', len(scene['images']), flush=True)
        if audit:
            final_state = state_hash(stream)
    if audit:
        # Simulate replacing every ordinary teacher read by a state-isolated student.
        with model.create_stream(output_device='cuda') as stream:
            for i, image in enumerate(scene['images']):
                if i not in keys:
                    continue
                cap.keep_taps = False
                pred = stream.online(image, persistent=True)
                if pred is not None and prediction_hash(pred) != expected_keys[i]:
                    raise RuntimeError(f'Skipping ordinary reads changed keyframe {i}')
            if state_hash(stream) != final_state:
                raise RuntimeError('Key-only final persistent state differs')
        audit_info['skip_all_ordinary_key_predictions_exact'] = True
        audit_info['skip_all_ordinary_final_state_exact'] = True
    data = dict(schema_version=1, scene=scene['scene'], split=scene['split'],
                metadata=dict(visit_id=scene['visit_id'], source_start=scene['source_start'],
                              teacher=model.metadata, audits=audit_info,
                              collection_seconds=time.time() - start, instrumented=True),
                images=scene['images'], key_ids=torch.tensor(sorted(keys), dtype=torch.int64),
                query_features=torch.cat(encoder), depth=torch.cat(depth),
                confidence=torch.cat(confidence), poses=torch.cat(poses),
                intrinsics=torch.cat(intrinsics), key_features=torch.cat(memory))
    assert data['query_features'].shape[0] == protocol['frames']
    assert data['key_features'].shape == (len(keys), 4, 581, 2048)
    for name in ('query_features', 'depth', 'confidence', 'poses', 'intrinsics', 'key_features'):
        if not torch.isfinite(data[name]).all():
            raise RuntimeError(f'Nonfinite cached {name}')
    temporary = path.with_suffix('.pt.tmp')
    torch.save(data, temporary)
    temporary.replace(path)
    print('saved', path.name, path.stat().st_size, 'bytes', 'audits', audit_info, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT/'outputs/lingbot_scene_reader/pilot/cache')
    p.add_argument('--train-scenes', type=int, default=4)
    p.add_argument('--val-scenes', type=int, default=2)
    p.add_argument('--frames', type=int, default=64)
    p.add_argument('--start', type=int, default=128)
    p.add_argument('--key-interval', type=int, default=4)
    p.add_argument('--audit', action='store_true', help='full persistent-state audit on first scene')
    p.add_argument('--plan-only', action='store_true')
    args = p.parse_args()
    if args.frames < 10 or args.key_interval < 2:
        p.error('Need ordinary frames after the initialization prefix')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    protocol = make_protocol(args)
    protocol['baseline_revision'] = subprocess.check_output(
        ['git', '-C', str(ROOT/'baseline/lingbot-map-v2'), 'rev-parse', 'HEAD'], text=True).strip()
    args.output.mkdir(parents=True, exist_ok=True)
    pp = args.output/'protocol.json'
    if pp.exists() and json.loads(pp.read_text()) != protocol:
        raise ValueError('Output directory already has a different protocol')
    pp.write_text(json.dumps(protocol, indent=2) + '\n')
    if args.plan_only:
        print(json.dumps({k:v for k,v in protocol.items() if k != 'scenes'}, indent=2))
        return
    weights = ROOT/'weight/lingbot-map-v2-base-streaming'
    model = load_model(weights/'model_weights.pt', config=weights/'config.json', compile=False, depth=True)
    capture = Capture(model)
    try:
        for index, scene in enumerate(protocol['scenes']):
            collect_scene(model, capture, scene, protocol, args.output, audit=args.audit and index == 0)
    finally:
        capture.close()


if __name__ == '__main__':
    main()
