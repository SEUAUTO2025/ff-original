"""Retrospective GT-aware marginal 3D utility, scored by the unchanged voxel metric."""
import argparse
import json
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

import region_report as report
from score import cloud_metrics
from score_clip import backproject, centroids, sampled_pixels
from uniform_region_oracle import BRANCH, SCENES, load_branch, tile_sum, top_mask


@dataclass
class Change:
    ids: np.ndarray
    counts: np.ndarray
    hits: int


def incidence(tree, points):
    if not len(points):
        return np.empty(0, dtype=np.int32)
    neighbours = tree.query_ball_point(points, .05, return_sorted=False)
    return np.fromiter((i for row in neighbours for i in row), dtype=np.int32)


def make_change(tree, base, alt):
    left, right = incidence(tree, base), incidence(tree, alt)
    both = np.concatenate((left, right))
    ids, inv = np.unique(both, return_inverse=True)
    delta = np.bincount(inv[len(left):], minlength=len(ids)) - np.bincount(inv[:len(left)], minlength=len(ids))
    hits = sum(a < .05 for a in tree.query(alt)[0]) - sum(a < .05 for a in tree.query(base)[0])
    return Change(ids[delta != 0], delta[delta != 0], int(hits))


def pick(groups, covers, precision_count, total, budget, coverage=True):
    covers = covers.copy()
    recall_count = np.count_nonzero(covers)
    chosen = []
    for changes in groups:
        ids = []
        for _ in range(budget):
            scores = np.full(len(changes), -np.inf)
            d_recall = []
            for j, c in enumerate(changes):
                before = covers[c.ids]
                after = before + c.counts
                dr = np.count_nonzero(after) - np.count_nonzero(before)
                d_recall.append(dr)
                if j not in ids:
                    precision = (precision_count+c.hits) / total
                    recall = (recall_count+dr) / len(covers)
                    scores[j] = (2*precision*recall / max(precision+recall, 1e-12)) if coverage else precision
            chosen_id = int(scores.argmax())
            ids.append(chosen_id)
            c = changes[chosen_id]
            covers[c.ids] += c.counts
            recall_count += d_recall[chosen_id]
            precision_count += c.hits
        chosen.append(ids)
    assert covers.min() >= 0
    return np.asarray(chosen)


def measure(seq, proposal='native'):
    meta, _, raw, gt = report.clip_data(seq)
    ids, offsets, truth, ordinary = report.depth_grid(seq)
    coarse = load_branch(seq, BRANCH, meta, gt, ids)
    fine = load_branch(seq, proposal, meta, gt, ids)
    sweep = (proposal != 'native')
    if sweep:
        assert np.array_equal(coarse['poses'], fine['poses'])
        with np.load(report.RAW/report.CLIPS[seq]/proposal/seq/'depth_samples.npz') as payload:
            np.testing.assert_array_equal(payload['same_pass_coarse'], coarse['depth'])
    ref = report.reference_cloud(seq)
    tree = cKDTree(ref)
    valid = np.isfinite(truth) & (truth > 0)
    x, y, _, _ = sampled_pixels()
    tiles = (np.arange(36)[:, None]//6)*8 + np.arange(64)[None, :]//8
    geometry = []
    options = []
    for j, off in enumerate(offsets):
        good = valid[j]
        def project(z):
            return backproject(x[good], y[good], z[j][good], coarse['ks'][j], coarse['aligned'][off])
        base = project(coarse['metric'])
        alt = project(fine['metric'])
        tile = tiles[good]
        geometry.append((base, alt, tile))
        if ordinary[j]:
            options.append([make_change(tree, base[tile == t], alt[tile == t]) for t in range(48)])

    all_points = np.concatenate([b for b, _, _ in geometry])
    hits = int((tree.query(all_points)[0] < .05).sum())
    cover = cKDTree(all_points).query_ball_point(ref, .05, return_length=True)
    scene = seq.split('/')[-1]
    stats_path = report.OUT/f'uniform_region_oracle_{scene}.json'
    official = report.read(stats_path) if stats_path.exists() and not sweep else None
    baseline = cloud_metrics(centroids([b for b, _, _ in geometry]), ref)['f1_05_percent']
    if official:
        assert abs(baseline - official['coarse_report_f1_05']) < 1.e-7
    losses = []
    for z in [coarse['metric'],fine['metric']]:
        err = np.zeros_like(truth,dtype=np.float64)
        err[valid] = np.abs(z[valid]-truth[valid])/truth[valid]
        losses.append(tile_sum(err[ordinary]))
    gain = losses[0]-losses[1]
    precision = hits / len(all_points)
    recall = np.count_nonzero(cover) / len(cover)
    map_gain = np.empty_like(gain)
    for i, changes in enumerate(options):
        for j, c in enumerate(changes):
            r = recall + (np.count_nonzero(cover[c.ids]+c.counts)-np.count_nonzero(cover[c.ids]))/len(cover)
            p = precision + c.hits/len(all_points)
            map_gain[i,j] = 2*r*p/max(r+p,1e-15)-2*recall*precision/max(recall+precision,1e-15)
    if not sweep:
        destination = report.OUT/f'utility_tiles_{scene}.npz'
        temporary = destination.with_suffix('.tmp.npz')
        np.savez(temporary,ids=ids[ordinary],map_gain=map_gain,depth_gain=gain)
        temporary.replace(destination)
    result = {'sequence': seq, 'fine_proposal': proposal,'ordinary_frames': int(ordinary.sum()),
              'coarse_f1': baseline, 'budgets': {}}
    def cloud_for(selected):
        points=[]
        for j,(base,alt,tile) in enumerate(geometry):
            mask=selected[ordinary[:j].sum(),tile] if ordinary[j] else np.zeros(len(tile),dtype=bool)
            points.append(np.where(mask[:,None],alt,base))
        return cloud_metrics(centroids(points),ref)['f1_05_percent']
    for budget in (2, 5):
        if official:
            data = official['budget'][str(budget)]['f1_05']
            row = dict(random_f1=data['random_mean'], memory_f1=data['memory'],gt_absrel_f1=data['oracle_for_absrel'])
        else:
            rng = np.random.default_rng(16321)
            random_values = [cloud_for(top_mask(rng.random(gain.shape),budget)) for _ in range(4)]
            row = dict(random_f1=float(np.mean(random_values)),gt_absrel_f1=cloud_for(top_mask(gain,budget)))
        result['budgets'][budget] = row
        for label, use_recall in [('gt_precision', False), ('gt_map', True)]:
            chosen = pick(options, cover, hits, len(all_points), budget, use_recall)
            points = []
            index = 0
            abs_error = 0.
            for j, (base, alt, tile) in enumerate(geometry):
                if not ordinary[j]:
                    points.append(base)
                    continue
                keep = np.isin(tile, chosen[index])
                index += 1
                points.append(np.where(keep[:, None], alt, base))
                mask = valid[j]
                z = np.where(keep, fine['metric'][j][mask], coarse['metric'][j][mask])
                abs_error += np.sum(np.abs(z-truth[j][mask])/truth[j][mask])
            scores = cloud_metrics(centroids(points), ref)
            row[label] = {'f1': scores['f1_05_percent'], 'p': scores['precision_05_percent'],
                          'r': scores['recall_05_percent'], 'absrel': 100*abs_error/valid[ordinary].sum()}
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scene')
    parser.add_argument('--sidecar',action='store_true')
    args = parser.parse_args()
    for split, seq in SCENES:
        report.CLIPS[seq] = split
    for scene in ['chess','heads']:
        report.CLIPS['7scenes/'+scene] = 'region_last'
    proposal = 'post_sweep.all_384' if args.sidecar else 'native'
    result = measure('7scenes/'+args.scene,proposal)
    result['protocol'] = ('Both branches independently scaled using their own keyframes. Fixed coarse cameras. '
                          'Greedy retrospective queries access full GT cloud, alternative '
                          'depths and complete coarse map. Marginals are computed on raw point coverage, reported '
                          'values recompute the standard voxelized point-cloud metric. This is an attainable offline '
                          'reference, not a deployable selector or a global maximum.')
    family = 'actual_sidecar_utility' if args.sidecar else 'map_utility'
    path = report.OUT/f'{family}_{args.scene}.json'
    path.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(path, flush=True)
