"""Choose a single scalar on Office for each compatible residual, then evaluate unchanged on remaining scenes."""
import hashlib
import json
from pathlib import Path

import numpy as np

from common_keyframe_alignment import OUT, keyframe_reference, require_paired
from score import sim3
from score_clip import sampled_pixels, registered_samples_for_image


REPORT = OUT.parent/'lingbot2_neural_regions'
SCENES = [('paired1', 'office'), ('heldout1', 'stairs'), ('kitchen1', 'redkitchen'),
          ('region_new', 'fire'), ('region_new', 'pumpkin'),
          ('region_last', 'chess'), ('region_last', 'heads')]
# Order gives exact metric ties to the smallest change.
ALPHAS = (0.0, -0.5, 0.5, -1.0, 1.0)
FAMILIES = {
    'paired_local_dpt_320_dev_control': ('steady_tiles.fixedpair_320', ()),
    'early_queries': ('fast_region.policylinear2short_384', ('fast_region.fixedlinear2short_384',)),
    'post_dino': ('post_neural.memory2_384', ('post_neural.shift2_384','post_neural.fixed2_384',
                                             'post_neural.rgbmemory2_384')),
    'post_rgb': ('post_neural.rgbmemory2_384', ()),
}


def truth_for(manifest, ids):
    # Copy only the scorer's exact registered points, never exposed to the inference algorithm.
    paths = [manifest['images'][i] for i in ids]
    digest = hashlib.sha256('\n'.join(paths).encode()).hexdigest()[:16]
    cache = REPORT/'residual_gt_cache'/f'{digest}.npy'
    if not cache.is_file():
        cache.parent.mkdir(exist_ok=True)
        _, _, u, v = sampled_pixels()
        truth = np.stack([registered_samples_for_image(p, u, v) for p in paths])
        np.save(cache, truth)
    return np.load(cache)


def one(split, scene, policy):
    seq = '7scenes/'+scene
    folder = OUT/split/policy/seq
    if not (folder/'meta.json').is_file():
        return None
    with np.load(folder/'depth_samples.npz') as data:
        needed = {'same_pass_coarse','routed_tiles','depth','ids'}
        if not needed.issubset(data.files):
            return None
        coarse, fine, ids, tiles = (data[key] for key in ('same_pass_coarse','depth','ids','routed_tiles'))
    meta, manifest, raw, gt, _, commits, _ = keyframe_reference(split,seq)
    require_paired(folder,meta)
    poses = np.load(folder/'poses.npy')
    scale = float(sim3(poses[commits,:3,3],gt[commits,:3,3])[0])
    ordinary = ~np.isin(ids,raw[commits])
    budget = 5 if policy == 'steady_tiles.fixedpair_320' else 2
    if not np.all(tiles.sum(axis=1)==budget*ordinary):
        raise ValueError(f'Unexpected tile count in {folder}')
    mask = tiles.reshape(-1,6,8).repeat(6,axis=1).repeat(8,axis=2)
    diff_outside = np.abs(fine[~mask]-coarse[~mask])
    truth = truth_for(manifest,ids)
    valid = np.isfinite(truth)&(truth>0)
    if not np.isfinite(coarse).all() or not np.isfinite(fine).all() or min(fine.min(),coarse.min())<=0:
        raise ValueError(f'Invalid depth in {folder}')
    baseline = coarse.astype('float64')*scale
    log_delta = np.log(fine.astype('float64')/coarse)
    region = mask&valid
    residual = log_delta[region]
    gt_delta = np.log(truth[region]/baseline[region])
    active = (residual!=0)&(gt_delta!=0)
    rows = {}
    tile_errors = []
    for alpha in ALPHAS:
        model = baseline*np.exp(alpha*log_delta)
        err = np.zeros_like(truth)
        np.divide(abs(model-truth), truth, where=valid, out=err)
        rows[alpha] = dict(all_absrel_pct=float(100*err[valid].mean()),
                           selected_absrel_pct=float(100*err[region].mean()),
                           group_sse=(err*region).reshape(16,4,-1).sum((1,2)))
        tile_errors.append((err*region).reshape(len(ids),6,6,8,8).sum((2,4))[tiles.reshape(-1,6,8)])
    # GT-only diagnostic for whether a future learned gate could use even the observed proposal.
    errors_by_alpha = np.stack(tile_errors)
    best_tile = np.argmin(errors_by_alpha,axis=0)
    return dict(keyframe_scale=scale, valid_samples=int(valid.sum()), selected_valid=int(region.sum()),
                selected_positive_raw_fraction=float((residual>0).mean()),
                selected_negative_raw_fraction=float((residual<0).mean()),
                selected_zero_raw_fraction=float((residual==0).mean()),
                selected_mean_log_delta=float(residual.mean()),
                selected_median_log_delta=float(np.median(residual)),
                selected_p90_abs_log_delta=float(np.percentile(abs(residual),90)),
                sign_agrees_with_gt_fraction=float((np.sign(residual[active])==np.sign(gt_delta[active])).mean()),
                oracle_tilewise_grid_selected_absrel_pct=float(100*errors_by_alpha.min(axis=0).sum()/region.sum()),
                oracle_tilewise_alpha_counts={str(alpha):int((best_tile==i).sum()) for i,alpha in enumerate(ALPHAS)},
                outside_changed=int((diff_outside!=0).sum()), outside_max_abs_delta=float(diff_outside.max()),
                groups_count=region.reshape(16,4,-1).sum((1,2)), options=rows)


def summarized(record, chosen):
    rows = record['options']
    baseline = rows[0.]
    applied = rows[chosen]
    original = rows[1.]
    difference = applied['group_sse']-baseline['group_sse']
    weights = record['groups_count']
    rng = np.random.default_rng(7)
    sims = rng.integers(0, len(weights), size=(4000,len(weights)))
    bootstrap = 100*difference[sims].sum(axis=1)/np.maximum(weights[sims].sum(axis=1),1)
    info = {k:v for k,v in record.items() if k not in ('options','groups_count')}
    names = ('all_absrel_pct','selected_absrel_pct')
    info.update({f'{k}_coarse_proposed_frozen':list(map(float,(baseline[k],original[k],applied[k]))) for k in names})
    info.update(frozen_selected_improving_16frame_groups=int((difference<0).sum()),
                frozen_selected_worsening_16frame_groups=int((difference>0).sum()),
                within_clip_frozen_selected_delta_pp_ci95=np.quantile(bootstrap,[.025,.975]).tolist())
    return info


def main():
    content = dict(protocol='Office alone selects each family scalar on global GT-valid AbsRel. Each other '
                            'sequence uses that frozen scalar. Exact same-pass depths, per-method per-sequence '
                            'Sim(3) scale from its committed camera centres. A negative change in AbsRel improves.',
                   alphas=sorted(ALPHAS), families={})
    cached = {}
    def load(split, scene, policy):
        key=(split,scene,policy)
        if key not in cached:
            cached[key]=one(split,scene,policy)
        return cached[key]

    for name,(policy,controls) in FAMILIES.items():
        record = load(*SCENES[0], policy)
        if record is None:
            content['families'][name]=dict(develop_policy=policy, waiting_for='Office same-pass diagnostics')
            continue
        alpha = min(ALPHAS, key=lambda v:record['options'][v]['all_absrel_pct'])
        family = dict(develop_policy=policy, frozen_alpha=alpha,
                      office_options={str(a):{k:v for k,v in opt.items() if k!='group_sse'}
                                      for a,opt in record['options'].items()},results={})
        for approach in (policy,*controls):
            clips = {}
            for split,scene in SCENES:
                test = load(split,scene,approach)
                if test is not None:
                    clips[scene]=summarized(test,alpha)
            if clips:
                family['results'][approach]=clips
        content['families'][name]=family
    path=REPORT/'residual_direction.json'
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(content,indent=2,allow_nan=False)+'\n')
    temp.replace(path)
    for family,values in content['families'].items():
        print(family, values.get('frozen_alpha','pending'))
        for policy,records in values.get('results',{}).items():
            for scene,record in records.items():
                print(' ',policy,scene,[round(v,4) for v in record['selected_absrel_pct_coarse_proposed_frozen']],
                      'outside',record['outside_changed'])


if __name__=='__main__':
    main()
