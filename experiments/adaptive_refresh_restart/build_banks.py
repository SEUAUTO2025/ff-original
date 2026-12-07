"""Produce causal relay branches with immutable native Uniform320 history, and audit a live Age8 policy."""
from collections import Counter
from dataclasses import dataclass
import gc
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/adaptive_refresh_restart/banks'
sys.path.insert(0, str(ROOT / 'experiments/relay_round1'))
from live import Tracker, Regional, Stream, load_model, gpu_only, DATA, uniform_keyframe_ids, dump
from tracking import splat, tensor


def rng_reset():
    torch.manual_seed(42)
    cv2.setRNGSeed(42)


@dataclass
class Branch:
    source: int
    geometry: dict
    tracker: Tracker

    @classmethod
    def create(cls, source, anchor):
        context = SimpleNamespace(rid=source, anchor_id=source)
        # estimate() updates this branch's 2D correspondences on every arrival.
        return cls(source, anchor, Tracker(context, 'stock_relay', False))

    def read(self, frame_id, current):
        base = self.geometry
        self.tracker.s.rid = frame_id
        try:
            transform = self.tracker.estimate(base['gray'], current, base['corners'], base['xyz'], base['k'])
        except cv2.error:
            transform = None
        counts = (0, 0, 0)
        if self.tracker.events and self.tracker.events[-1][0] == frame_id:
            event = self.tracker.events[-1]
            counts = event[3:6]  # entering tracks, surviving tracks, RANSAC inliers
        if transform is None:
            return None, None, 0., counts
        dev = base['depth'].device
        depth, _, coverage = splat(base['point'], base['conf'], base['K'], *current.shape,
                                   tensor(transform, dev), base['depth'])
        if coverage < .80:
            return None, None, coverage, counts
        return base['c2w'] @ np.linalg.inv(transform), depth, coverage, counts


def bank_arrays(n, g):
    shape = (n, g+1)
    return dict(ok=np.zeros(shape, bool), attempted=np.zeros(shape, bool),
                match_pose=np.full((*shape, 4,4), np.nan, np.float32),
                depth_rel=np.full(shape, np.nan, np.float32),
                coverage=np.full(shape, np.nan, np.float32),
                track_counts=np.zeros((*shape,3), np.int32),
                depth_sample=np.full((*shape,36,64), np.nan, np.float32),
                native_pose=np.empty((n,4,4),np.float32), native_K=np.empty((n,3,3), np.float32))


def sampled(depth):
    return depth.reshape(288,512)[4::8,4::8].float().cpu().numpy()


def prefix(model, stream, manifest, commits, start):
    for absolute in sorted(x for x in commits if x < start):
        stream.rid = absolute
        image = model.prepare(manifest['images'][absolute]).to(model.device)
        Stream.online(stream, image, persistent=True)


@torch.inference_mode()
def build(model, job, g):
    seq, start, n = job['seq'], job['start'], job['length']
    manifest = json.loads((DATA / seq / 'manifest.json').read_text())
    commits = set(uniform_keyframe_ids(manifest['frames'], prefix=8))
    ids = np.arange(start, start+n)
    assert start in commits
    flags = np.isin(ids, list(commits))
    data = bank_arrays(n,g)
    branches = []
    rng_reset()
    s = Regional(model, 'matching')
    model._stream = s
    try:
        prefix(model,s,manifest,commits,start)
        for j,i in enumerate(ids.tolist()):
            s.rid = i
            image = model.prepare(manifest['images'][i]).to(model.device)
            prediction = Stream.online(s, image, persistent=bool(flags[j]))
            s.anchor_update(image, prediction)
            root = s.anchor
            data['native_pose'][j] = root['c2w']
            data['native_K'][j] = root['k']
            data['ok'][j,0] = True
            data['match_pose'][j,0] = root['c2w']
            data['depth_rel'][j,0] = 0.
            data['coverage'][j,0] = 1.
            data['depth_sample'][j,0] = sampled(root['depth'])
            live = []
            if not flags[j]:
                for branch in branches:
                    age = i - branch.source
                    if age > g:
                        continue
                    data['attempted'][j,age] = True
                    pose, depth, coverage, counts = branch.read(i, root['gray'])
                    data['coverage'][j,age] = coverage
                    data['track_counts'][j,age] = counts
                    if pose is None:
                        continue  # Stock failure pays for a native read and starts a new reference.
                    data['ok'][j,age] = True
                    data['match_pose'][j,age] = pose
                    data['depth_rel'][j,age] = float((torch.abs(depth-root['depth']) /
                                                       root['depth'].clamp_min(1e-6)).mean())
                    data['depth_sample'][j,age] = sampled(depth)
                    if age < g:
                        live.append(branch)
            # Any successful optional native paid call produces the same true reference
            # for a particular i. Permanent writes reset every legitimate relay branch.
            branches = [*live, Branch.create(i, root)]
    finally:
        s.close()
    data.update(ids=ids, commit=flags, gt_pose=np.load(manifest['gt'])[ids], seq=seq,
                dataset=manifest['dataset'], scene=manifest['scene'], gap=g, source_frames=manifest['frames'],
                frame_list_sha256=manifest['frame_list_sha256'])
    assert np.isfinite(data['match_pose'][data['ok']]).all() and np.isfinite(data['depth_rel'][data['ok']]).all()
    return manifest, commits, data


@torch.inference_mode()
def audit(model, seq, manifest, commits, data):
    # Interleave actual stock direct native writes/reads with actual stock relay attempts;
    # compare to selecting one branch-table row per frame. No state is shared between runs.
    rng_reset()
    s = Regional(model, 'matching')
    model._stream = s
    hook = Tracker(s,'stock_relay',False)
    s.estimate = hook.estimate
    start = int(data['ids'][0])
    selected_root = 0
    poses, depths, refs, acts = [], [], [], []
    try:
        prefix(model,s,manifest,commits,start)
        for j, i in enumerate(data['ids'].tolist()):
            s.rid = i
            im = model.prepare(manifest['images'][i]).to(model.device)
            commit = i in commits
            age = j-selected_root
            expected = ('write' if commit else 'refresh' if age >= 8 else
                        'match' if data['ok'][j,age] else 'fallback')
            col = age if expected=='match' else 0
            if not commit and age<8:
                assert data['attempted'][j,age]
            if commit or i-s.anchor_id>=8:
                pred = Stream.online(s, im, persistent=commit)
                s.anchor_update(im,pred)
                kind = 'write' if commit else 'refresh'
            else:
                pred = s.online(im,persistent=False)
                kind = 'match' if s.tracked else 'fallback'
            if expected != 'match':
                selected_root = j
            assert kind==expected and s.anchor_id==int(data['ids'][selected_root]), (seq,i,kind,expected,s.anchor_id)
            p = pred['poses_c2w'][-1].float().cpu().numpy()
            d = sampled(pred['depth'][-1])
            np.testing.assert_array_equal(p, data['match_pose'][j,col], err_msg=f'{seq} pose at {i}')
            np.testing.assert_array_equal(d, data['depth_sample'][j,col], err_msg=f'{seq} sampled depth at {i}')
            poses.append(p.copy());depths.append(d.copy());refs.append(s.anchor_id);acts.append(kind)
    finally:
        s.close()
        del s.estimate
        hook.s=None
    archive = ROOT/'outputs/write_value_round1/relay/live'/seq.replace('/','-')/'r0/8-stock_relay.npz'
    count = 0
    if archive.exists():
        with np.load(archive) as z:
            eligible=data['ids']<len(z['poses'])
            idx=data['ids'][eligible]
            if len(idx):
                for key, ours in [('poses',poses),('depth',depths),('refs',refs),('actions',acts)]:
                    np.testing.assert_array_equal(np.asarray(ours)[eligible], z[key][idx],
                                                  err_msg=f'{seq} original full-prefix archive {key}')
            count=len(idx)
    return dict(seq=seq,start=start,frames=len(acts),age8_counts=dict(Counter(acts)),
                live_sequence_route_pose_and_sampled_depth_exact=True,source_archive_exact_frames=count,
                true_native_calls=int(sum(x!='match' for x in acts)),
                attempted=int(data['attempted'].sum()),success=int((data['ok'][:,1:]).sum()))


def main():
    plan = json.loads((OUT/'plan.json').read_text())
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    rng_reset()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    w=ROOT/'weight/lingbot-map-v2-base-streaming'
    model=load_model(w/'model_weights.pt', config=w/'config.json', compile=True, depth=True,
                     max_frames=1024, device='cuda')
    warm=json.loads((DATA/'kitti/07/manifest.json').read_text())['images'][:12]
    model.warmup(warm, output_device='cuda')
    gpu_only()
    for j,job in enumerate(plan['jobs']):
        path=OUT/job['filename']
        record=path.with_suffix('.audit.json')
        if path.exists() and record.exists():
            continue
        print(f"BANK {j+1}/{len(plan['jobs'])} {job['seq']} {job['start']}",flush=True)
        dump(OUT/'progress.json',dict(state='running',window=job['filename'],completed=j))
        mf,commits,data=build(model,job,plan['gap'])
        gc.collect()
        torch.cuda.empty_cache()
        result=audit(model,job['seq'],mf,commits,data)
        tmp=path.with_suffix('.partial.npz')
        np.savez_compressed(tmp,**data)
        tmp.replace(path)
        dump(record,result)
        print('AUDITED',result,flush=True)
        del data
        gc.collect()
        torch.cuda.empty_cache()
        gpu_only()
    dump(OUT/'progress.json',dict(state='complete',completed=len(plan['jobs'])))
    (OUT/'GPU_done').touch()


if __name__=='__main__':
    main()
