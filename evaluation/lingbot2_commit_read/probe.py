"""Matched-layout intervention on committed versus transient history reads."""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from lingbot_map2 import load_model
from lingbot_map2.utils.load_fn import uniform_keyframe_ids

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'acc-research/experiments/lingbot2_history'))
from caches import SpatialCache
from stream import Stream


def digest(tensors):
    result = hashlib.sha256()
    for tensor in tensors:
        result.update(tensor.contiguous().view(torch.uint8).cpu().numpy())
    return result.hexdigest()


def fingerprint(stream, previous, depth):
    cache = stream._paged
    patches, specials = [], []
    for index in range(previous, cache.count):
        start = cache.full_slot(index)
        patches.append(cache.pool[:, start:start + cache.full_pages])
        for token in range(index * 5, (index + 1) * 5):
            page, offset = divmod(token, cache.page_size)
            specials.append(cache.pool[:, cache.special_start + page, :, offset])
    camera = [bank[key][:, :, previous:] for bank in stream._camera for key in sorted(bank)]
    return dict(patch=digest(patches), special=digest(specials), camera=digest(camera),
                depth=digest([depth]))


def run(model, manifest, label, out):
    images = manifest['images']
    persistent = set(uniform_keyframe_ids(len(images), prefix=8))
    stream = Stream(model, output_device='cuda')
    model._stream = stream
    poses, hashes = [], {}
    eligible = dict(commit=0, transient=0)
    out.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(images):
        commit = index in persistent
        previous = stream._count
        if stream.ready:
            sampled = label == 'D' or (label == 'B' and not commit) or (label == 'C' and commit)
            stream._paged.sampled_read = sampled
            if previous >= 24 and sampled:
                eligible['commit' if commit else 'transient'] += 1
        pred = stream.online(model.prepare(image).to('cuda'), persistent=commit)
        if pred is not None:
            poses.extend(pred['poses_c2w'].reshape(-1, 4, 4).float().cpu().numpy())
            if commit:
                hashes[index] = fingerprint(stream, previous, pred['depth'])
        if index % 200 == 0:
            print(label, index+1, '/', len(images), flush=True)
    assert stream._count == len(persistent) and len(poses) == len(images) and np.isfinite(poses).all()
    stream.close()
    np.save(out/'poses_raw.npy', poses)
    (out/'commit_hashes.json').write_text(json.dumps(hashes))
    (out/'inference.json').write_text(json.dumps(dict(model=label, frames=len(images),
        frame_list_sha256=manifest['frame_list_sha256'], keyframes=sorted(persistent),
        sampled_frames_with_aged_history=eligible, window=64, recent_including_current=16,
        page_size=144, tile=[2,2], anchor_frames=8), indent=2))
    print('finished', label, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    weights = ROOT/'weight/lingbot-map-v2-base-streaming'
    model = load_model(weights/'model_weights.pt', config=weights/'config.json', compile=True, depth=True)
    model.warmup(manifest['images'][:10], output_device='cuda')
    model.local_layers = []
    model.cache_factory = partial(SpatialCache, 'sample', recent=16, tile=(2,2), retain_full_history=True)
    with torch.inference_mode():
        for label in 'ABCD':
            out = args.output/label
            if not (out/'inference.json').exists():
                run(model, manifest, label, out)
