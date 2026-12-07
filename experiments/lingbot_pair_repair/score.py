"""Score frozen repair pilots against the common 7Scenes surface-budget protocol."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / 'surface_budget'))
from geometry_fused import calc
from geometry_points import point_counts
from score_common import open_sequence, pose_err, read

ARCHIVE = ROOT / 'outputs/surface_budget'
OUT = ROOT / 'outputs/lingbot_pair_repair'
SCENES = ('pumpkin_seq-07_16', 'fire_seq-03_144', 'chess_seq-03_0')
BASELINES = ('full', 'matching', 'key4', 'quarter_memory')


def metrics(pack, native, gt, sequence):
    np.testing.assert_array_equal(pack['ids'], gt['ids'])
    np.testing.assert_array_equal(pack['key'], gt['key'])
    assert (pack['z'].shape == gt['depth'].shape and np.isfinite(pack['z']).all()
            and np.all(pack['z'] > 0) and np.isfinite(pack['pose']).all())
    clouds = calc(pack, native, gt, sequence)
    scale = clouds['metric_scale']
    support = pack['conf'] > 0
    depth = scale * pack['z']
    hit = support & (np.abs(depth - gt['depth']) <= .05)
    ordinary = ~gt['key'][:, None, None]
    new = ordinary & (gt['mask'] == 2)
    seen = ordinary & (gt['mask'] == 1)
    uv = np.stack([gt['x'], gt['y'], np.ones_like(gt['x'])], axis=-1)
    counts = np.zeros(4, dtype=int)
    for i in np.flatnonzero(~gt['key']):
        rays = uv @ np.linalg.inv(gt['K'][i]).T
        counts += point_counts(depth[i], gt['depth'][i], support[i], new[i], rays)
    p = counts[0] / max(1, counts[1])
    r = counts[2] / max(1, counts[3])
    ate, rotation_rpe = pose_err(pack['pose'], gt['c2w'])
    row = dict(new_hit=100*hit[new].mean(), new_support=100*support[new].mean(),
               seen_hit=100*hit[seen].mean(), new_f1=200*p*r/max(1e-12, p+r),
               fused_new_f1=clouds['novel']['f1_pct'], fused_all_f1=clouds['entire']['f1_pct'],
               ate_cm=100*ate, rotation_rpe_deg=rotation_rpe, n_new=int(new.sum()),
               n_frames=len(pack['ids']), scale=scale)
    if 'repair' in pack:
        mask = pack['repair'].astype(bool)
        row['new_repair_hits'] = int((mask & new & hit).sum())
        row['repair_frames'] = int(mask.reshape(len(mask), -1).any(1).sum())
    if 'sec' in pack:
        sec = pack['sec']
        assert sec.shape == pack['ids'].shape and np.all(sec > 0) and np.isfinite(sec).all()
        row.update(fps=1/sec.mean(), p95_ms=1000*np.quantile(sec,.95))
    return row, hit & new, new


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('group', choices=('archive','live','replay'))
    args = ap.parse_args()
    results, paired = {}, {}
    for scene in SCENES:
        src = ARCHIVE/'ling'/scene if args.group == 'archive' else OUT/args.group/scene
        paths = [src/(k+'.npz') for k in BASELINES] if args.group == 'archive' else sorted(src.glob('*.npz'))
        if not paths:
            raise FileNotFoundError(src)
        gt = read(ARCHIVE/'geometry'/(scene+'.npz'))
        native_path = ARCHIVE/'ling'/scene/'full.npz'
        if args.group == 'live':
            # The key8 estimator emits a complete native result on the last warm key.
            native_path = src/('full.npz' if (src/'full.npz').is_file() else 'matching.npz')
        native = read(native_path)
        seq = open_sequence('7scenes/'+scene.rsplit('_',1)[0])
        scene_results, hit_masks, packs = {}, {}, {}
        for path in paths:
            pack = read(path)
            if 'ids' not in pack:
                continue
            scene_results[path.stem], hit_masks[path.stem], new = metrics(pack, native, gt, seq)
            packs[path.stem] = pack
            if args.group == 'live':
                timings = [json.loads(rep.read_text()) for rep in sorted(src.glob(path.stem+'.r*.json'))]
                if scene == 'pumpkin_seq-07_16' and path.stem != 'full':
                    timings = [t for t in timings if t['rep'] in (1, 2)]
                if timings and all('fps' in t and 'p95_ms' in t for t in timings):
                    scene_results[path.stem].update(
                        fps=float(np.median([t['fps'] for t in timings])),
                        p95_ms=float(np.median([t['p95_ms'] for t in timings])),
                        repetitions=len(timings))
        if args.group == 'live' and 'matching' in packs:
            ref = packs['matching']
            for m in ('previous','single','pair_self','pair','pair_memory'):
                if m not in packs:
                    continue
                candidate = packs[m]
                for field in ('pose', 'warm_z', 'warm_pose', 'tracked','K'):
                    np.testing.assert_array_equal(ref[field], candidate[field])
                observed = ref['conf'] > 0
                np.testing.assert_array_equal(ref['z'][observed], candidate['z'][observed])
            if 'full' in packs:
                np.testing.assert_array_equal(packs['full']['warm_z'],ref['warm_z'])
            if all(m in packs for m in ('single','pair','pair_self','previous')):
                for m in ('pair','pair_self','previous'):
                    np.testing.assert_array_equal(packs[m]['roi'], packs['single']['roi'])
        results[scene] = scene_results
        if 'single' in packs and 'pair' in packs:
            a, b = packs['single'], packs['pair']
            if not np.array_equal(a['roi'], b['roi']):
                raise ValueError('single and pair received different ROIs')
            np.testing.assert_allclose(a['pose'], b['pose'], rtol=0, atol=1e-5)
            eligible = new & a['roi'].astype(bool)
            h1, h2 = hit_masks['single'], hit_masks['pair']
            paired[scene] = dict(new_in_roi=int(eligible.sum()),
                                 gained=int((~h1 & h2 & eligible).sum()),
                                 lost=int((h1 & ~h2 & eligible).sum()),
                                 roi_sha256=hashlib.sha256(a['roi'].tobytes()).hexdigest())
    methods = set.intersection(*(set(x) for x in results.values()))
    macro = {}
    for method in sorted(methods):
        rows = [v[method] for v in results.values()]
        macro[method] = {k:float(np.mean([r[k] for r in rows])) for k in rows[0]
                         if k not in ('n_frames','n_new','scale')}
    result = dict(group=args.group, per_scene=results, macro=macro, paired=paired)
    (OUT/(args.group+'_scores.json')).write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(macro, indent=2))


if __name__ == '__main__':
    main()
