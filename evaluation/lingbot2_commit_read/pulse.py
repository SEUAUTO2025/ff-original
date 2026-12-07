"""Single-frame interventions with independent histories at three KITTI locations."""
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np
import torch
from probe import ROOT, SpatialCache, Stream, uniform_keyframe_ids, load_model


def replay(model, images, commits, observed, pulse):
    stream = Stream(model, output_device='cuda')
    model._stream = stream
    records = {}
    for frame in range(max(observed) + 1):
        if frame not in commits and frame not in observed:
            continue
        if stream.ready:
            stream._paged.sampled_read = frame == pulse
        pred = stream.online(model.prepare(images[frame]).to('cuda'), persistent=frame in commits)
        if frame in observed:
            records[frame] = (pred['poses_c2w'].reshape(4,4).float().cpu().numpy(),
                              pred['depth'].flatten().float().cpu().numpy())
    stream.close()
    return records


def run():
    folder = Path(sys.argv[1])
    manifest = json.loads((ROOT/'evaluation/lingbot2_vs_abot_20261130/data/kitti/09/manifest.json').read_text())
    images = manifest['images']
    commits = sorted(uniform_keyframe_ids(len(images), prefix=8))
    full_poses = np.load(folder/'A/poses_raw.npy')
    scale = json.loads((folder/'A/pose_alignment.json').read_text())['scale']
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    weights = ROOT/'weight/lingbot-map-v2-base-streaming'
    model = load_model(weights/'model_weights.pt', config=weights/'config.json', compile=True, depth=True)
    model.warmup(images[:10], output_device='cuda')
    model.local_layers = []
    model.cache_factory = partial(SpatialCache, 'sample', recent=16, tile=(2,2), retain_full_history=True)
    report = []
    for slot in (80, 160, 240):
        keyframe = commits[slot]
        assert keyframe-1 not in commits
        schedules = {}
        for pulse in [keyframe-1, keyframe]:
            future = [k for k in commits if k > pulse]
            schedules[pulse] = dict(current=pulse, next_frame=pulse+1,
                                    **{f'commit_plus_{h}': future[h-1] for h in [1,2,4,8,16]})
        observed = {i for schedule in schedules.values() for i in schedule.values()}
        reference = replay(model, images, set(commits), observed, None)
        for i,(pose, _) in reference.items():
            np.testing.assert_array_equal(pose, full_poses[i])
        for pulse, schedule in schedules.items():
            perturbed = replay(model, images, set(commits), observed, pulse)
            metrics = {}
            for name, i in schedule.items():
                pose, depth = perturbed[i]
                base_pose, base_depth = reference[i]
                metrics[name] = dict(frame=i,
                    position_delta_m=float(np.linalg.norm(pose[:3,3]-base_pose[:3,3])*scale),
                    depth_relative_l1=float(np.abs(depth-base_depth).sum()/np.abs(base_depth).sum()))
            report.append(dict(role='commit' if pulse==keyframe else 'transient', pulse=pulse, metrics=metrics))
        print('completed event pair', keyframe, flush=True)
    (folder/'single_pulse.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    with torch.inference_mode():
        run()
