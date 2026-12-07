"""Price local native-depth upgrades of the actual fused uniform384 branch in metric units."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch

import region_report as report
from common_keyframe_alignment import CLIPS, require_paired
from region_policy import Anchor, anchor_mismatch, sampled
from score import cloud_metrics, sim3, transform
from score_clip import backproject, centroids, sampled_pixels

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'baseline/lingbot-map-v2'))
from lingbot_map2.utils.load_fn import load_images


SCENES = (*CLIPS, ('region_new', '7scenes/fire'), ('region_new', '7scenes/pumpkin'))
BRANCH = 'fast_region.uniform_384'


def load_branch(seq, policy, meta, gt, ids):
    folder = report.RAW / report.CLIPS[seq] / policy / seq
    require_paired(folder, meta)
    poses = np.load(folder / 'poses.npy').astype(np.float64)
    writes = np.isin(meta['raw_ids'], meta['commit_ids'])
    scale, rotation, offset = sim3(poses[writes, :3, 3], gt[writes, :3, 3])
    aligned = poses.copy()
    aligned[:, :3, 3] = transform(poses[:, :3, 3], scale, rotation, offset)
    aligned[:, :3, :3] = rotation @ Rotation.from_matrix(poses[:, :3, :3]).as_matrix()
    with np.load(folder / 'depth_samples.npz') as payload:
        np.testing.assert_array_equal(ids, payload['ids'])
        zs = payload['depth'].astype(np.float64)
        ks = payload['intrinsics']
    if not np.all(np.isfinite(zs) & (zs > 0)):
        raise ValueError(f'Unexpected invalid archived prediction in {folder}')
    return dict(scale=scale, poses=poses, aligned=aligned, metric=zs*scale, depth=zs, ks=ks)


def tile_sum(field):
    return field.reshape(-1,6,6,8,8).sum((2,4)).reshape(-1,48)


def causal_scores(meta, manifest, raw, ids, coarse):
    scores, history, ages = [], [], []
    anchor = None
    writes = set(meta['commit_ids'])
    for i, frame in enumerate(ids):
        rgb = sampled(load_images([manifest['images'][frame]])[0,0])
        depth = torch.from_numpy(coarse['depth'][i]).float()
        pose = torch.from_numpy(coarse['poses'][frame-raw[0]]).float()
        if frame in writes:
            anchor = Anchor(depth, rgb, torch.from_numpy(coarse['ks'][i]).float(), pose)
            last = int(frame)
            history.append(int(frame))
            continue
        if anchor is None:
            raise ValueError('Archived reference missing before ordinary frame.')
        scores.append(anchor_mismatch(rgb, depth, pose, anchor).numpy())
        ages.append(int(frame)-last)
    return np.stack(scores), history, ages


def top_mask(score, budget):
    chosen = np.argsort(-score, axis=1, kind='stable')[:,:budget]
    mask = np.zeros(score.shape, dtype=bool)
    np.put_along_axis(mask, chosen, True, axis=1)
    return mask


def relative_scale_diagnostic(coarse, fine, writes):
    fit = lambda ix: sim3(fine['poses'][ix,:3,3], coarse['poses'][ix,:3,3])[0]
    ids = np.flatnonzero(writes)
    expected = fine['scale']/coarse['scale']
    # The full-clip ratio only diagnoses the evaluation gauge. Prefix fits use
    # previous predicted cameras and are available when the two banks both exist.
    errors = [abs(fit(ids[:n])/expected-1)*100 for n in range(8,len(ids))]
    return dict(fine_to_coarse_metric=expected, full_clip_no_gt_fit=fit(ids),
                prior_only_relative_error_p50_p90_percent=np.percentile(errors,[50,90]).tolist(),
                prior_only_first_fit_after_keys=8)


def evaluate(seq, do_cloud=True, seed_count=4):
    meta, manifest, raw, gt = report.clip_data(seq)
    ids, offsets, truth, ordinary = report.depth_grid(seq)
    coarse = load_branch(seq, BRANCH, meta, gt, ids)
    fine = load_branch(seq, 'native', meta, gt, ids)
    score, archived, ages = causal_scores(meta, manifest, raw, ids, coarse)
    ok = np.isfinite(truth) & (truth>0)
    errors = []
    for depth in (coarse['metric'],fine['metric']):
        err = np.zeros_like(truth)
        err[ok] = abs(depth[ok]-truth[ok])/truth[ok]
        errors.append(tile_sum(err[ordinary]))
    low_loss, full_loss = errors
    gain = low_loss-full_loss
    valid = int(ok[ordinary].sum())
    def pct(value):
        return float(100*value/valid)
    data = dict(sequence=seq, coarse_branch=BRANCH, fine_branch='native',raw_frames=len(raw),sampled_frames=len(ids),
                ordinary_frames=int(ordinary.sum()), gt_pixels=valid, scales_m=dict(coarse=coarse['scale'],native=fine['scale']),
                archived_keyframes=archived, ordinary_to_archived_ref_age=[min(ages), max(ages)],
                coarse_absrel=pct(low_loss.sum()), native_absrel=pct(full_loss.sum()))
    data['relative_scale'] = relative_scale_diagnostic(coarse,fine,np.isin(raw,meta['commit_ids']))
    branches = ((BRANCH,coarse),('native',fine))
    for policy,branch in branches:
        numbers, issue = report.collect(seq,policy,do_cloud)
        if issue:
            raise ValueError(issue)
        key = 'coarse' if policy==BRANCH else 'native'
        assert abs(numbers[2]-data[key+'_absrel'])<1e-8
        data[key+'_report_f1_05'] = numbers[3]
    block = (ids[ordinary]-raw[0])//16
    blocks = int(block.max())+1
    bootstrap = np.random.default_rng(15902).integers(blocks,size=(2048,blocks))
    count = np.bincount(block,weights=ok[ordinary].sum((1,2)),minlength=blocks)
    denominator = count[bootstrap].sum(1)
    def interval(per_frame):
        numerator = np.bincount(block,weights=per_frame,minlength=blocks)
        vals = 100*numerator[bootstrap].sum(1)/denominator
        return np.percentile(vals,[2.5,97.5]).tolist()

    def score_cloud(z):
        x,y,_,_ = sampled_pixels()
        frames = [backproject(x[ok[j]],y[ok[j]],z[j,ok[j]],coarse['ks'][j],coarse['aligned'][offset]) for j,offset in enumerate(offsets)]
        return cloud_metrics(centroids(frames), report.reference_cloud(seq))['f1_05_percent']
    def cloud_mask(mask):
        pixels = mask.reshape(-1,6,8).repeat(6,axis=1).repeat(8,axis=2)
        z = coarse['metric'].copy()
        z[ordinary] = np.where(pixels,fine['metric'][ordinary],z[ordinary])
        return score_cloud(z)
    if do_cloud:
        assert abs(score_cloud(coarse['metric'])-data['coarse_report_f1_05'])<1e-8
        data['all_ordinary_native_depth_with_coarse_cameras_f1_05'] = cloud_mask(np.ones_like(gain,dtype=bool))

    out = {}
    for budget in (2,5):
        selected = top_mask(score,budget)
        oracle = top_mask(gain,budget)
        saved = (selected*gain).sum(1)
        oracle_saved = (oracle*gain).sum(1)
        rand_saved = budget/48*gain.sum(1)
        shuffled = (selected.sum(0,keepdims=True)-selected)/(len(selected)-1)
        shuffle_saved = (shuffled*gain).sum(1)
        values = dict(oracle=pct(low_loss.sum()-oracle_saved.sum()),random_expected=pct(low_loss.sum()-rand_saved.sum()),
                      memory=pct(low_loss.sum()-saved.sum()), shuffled_expected=pct(low_loss.sum()-shuffle_saved.sum()),
                      memory_vs_random_pp=pct((saved-rand_saved).sum()), memory_vs_shuffle_pp=pct((saved-shuffle_saved).sum()),
                      memory_vs_random_block_ci95_pp=interval(saved-rand_saved), memory_vs_shuffle_block_ci95_pp=interval(saved-shuffle_saved))
        if do_cloud:
            rng = np.random.default_rng(16321)
            random, shuffle = [], []
            row = np.arange(len(selected))
            for shift in rng.permutation(np.arange(1,len(row)))[:seed_count]:
                shuffle.append(cloud_mask(selected[(row+shift)%len(row)]))
                random.append(cloud_mask(top_mask(rng.random(score.shape),budget)))
            values['f1_05'] = dict(memory=cloud_mask(selected), oracle_for_absrel=cloud_mask(oracle),
                                   shuffled_realizations=shuffle, random_realizations=random,
                                   shuffled_mean=float(np.mean(shuffle)), random_mean=float(np.mean(random)))
        out[str(budget)]=values
    data['budget']=out
    data['method']='Native and fast_uniform384 independently fit Sim(3) at the same keyframe camera centers. Metric depths share metre units for retrospective per-tile substitution only. GT alignment/scoring is evaluator-only. Causal selector sees the coarse model, RGB and most recent archived sampled causal key (36x64); runtime has newer, denser committed keys. Random and time-shuffle AbsRel are exact expectations; shuffle excludes own frame. F1 is pooled over all 64 sparse frames, retaining coarse camera poses/intrinsics/writes for every spliced/fixed-budget policy. Baseline/native independently cross-checked with region_report.depth_metrics. F1 random and shuffle use four fixed samples. Oracle optimizes ordinary-frame AbsRel, not cloud F1.'
    return data


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene', required=True)
    parser.add_argument('--no-cloud',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    for pair,seq in SCENES:
        report.CLIPS[seq]=pair
    seq='7scenes/'+args.scene
    result=evaluate(seq,not args.no_cloud)
    suffix='_depthonly' if args.no_cloud else ''
    output=report.OUT / f'uniform_region_oracle_{args.scene}{suffix}.json'
    target=output.with_suffix('.tmp')
    target.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    target.replace(output)
    print(output,flush=True)
