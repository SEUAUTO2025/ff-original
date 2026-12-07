"""Intervene on raw inputs of frozen learned controllers, replaying original pairs.

Use discovery means already present in the saved fit. The mean for each of v2's
six raw-feature centers is averaged across members so they see the same image.
The result is a diagnostic; it is not a re-trained clock-only model.
"""
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from train_controller import Controller, KEYS, OLD, BASE, run_v1, route_c, Clip


def load_inputs():
    original = OLD / 'imitation'
    with np.load(original / 'frozen_fit.npz') as z:
        v1 = tuple(z[k] for k in ('mu', 'sd', 'qt', 'w'))
    cut = json.loads((original / 'frozen.json').read_text())['threshold']
    v2 = Controller.load()
    return {
        'v1': (v1[0], lambda c: run_v1(c, v1, cut)),
        'v2': (v2.m['mu'].mean(axis=0)[:10], lambda c: route_c(c, v2.stats(c.X), v2.con)),
    }


def main():
    rules = load_inputs()
    out = BASE / 'attribution'
    # A populated eval.csv is the freeze-before-unblind record and numerical reference.
    refs = {(r['clip'], r['rule']): r for r in csv.DictReader((BASE/'controller/eval.csv').open())}
    tables = {}
    for folder in (BASE.parent/'key4_refresh_value/pairs', OLD/'confirm/pairs', BASE/'test_pairs'):
        tables.update({p.stem: p for p in folder.glob('*.npz')})
    interventions = {'intact':slice(10,10), 'without_thumbnail':slice(4,10), 'without_thumbnail_or_previous_coverage':slice(3,10)}
    rows = []
    for (clip, method), ref in refs.items():
        if method not in rules or ref['split'] == 'discovery_fit':
            continue
        center, replay = rules[method]
        c = Clip(tables[clip])
        features = np.load(BASE / 'controller/cache' / f'{clip}.npy')
        for name, cols in interventions.items():
            c.X = features.copy()
            c.X[:,:,cols] = center[cols]
            result = replay(c)
            if name == 'intact':
                np.testing.assert_allclose(result,[float(ref[k]) for k in KEYS],rtol=1e-8,atol=1e-10)
            rows.append(dict(split=ref['split'],clip=clip,policy=method,intervention=name,**dict(zip(KEYS,result))))
    with (out/'frozen_input_ablation.csv').open('w') as f:
        w = csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    refdir = defaultdict(list)
    for r in rows:
        refdir[r['split'],r['policy'],r['intervention']].append(r)
    refs_by_clip = {r['clip']:r for r in refs.values() if r['rule']=='fixed'}
    def summary(rs):
        return (sum(int(r['native']) for r in rs),
                np.mean([r['ate']/float(refs_by_clip[r['clip']]['ate']) for r in rs]),
                np.mean([r['depth']-float(refs_by_clip[r['clip']]['depth']) for r in rs]))
    lines=['# Frozen-input ablation','',
           'Masks use means stored in the discovery fits. Mandatory writes, raw clock, last anchor age, PnP fallback and evaluator stay as deployed. Removing thumbnails leaves the prior matched-frame coverage signal. Removing both keeps the age and clock features. Replacing features with their training means is an intervention on frozen weights and can make unusual feature combinations. Values do not estimate a causal share of runtime. All intact rows reproduced archived scores to numerical tolerance.',
           '', '| split | policy | inputs | full calls | average ATE / fixed | average depth difference vs fixed (pp) |',
           '|---|---|---|---:|---:|---:|']
    for k,rs in refdir.items():
        n,a,d=summary(rs)
        lines.append(f'| {k[0]} | {k[1]} | {k[2]} | {n} | {a:.4f} | {d:+.3f} |')
    (out/'frozen_input_ablation.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[-6:]))


if __name__=='__main__':
    main()
