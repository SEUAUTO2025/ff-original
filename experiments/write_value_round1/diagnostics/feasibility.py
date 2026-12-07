"""Frozen read/write counterfactual with perfect neural memory on the original pair archives.
Causal routes never use GT or pair success before attempting the match. Synthetic
anchor branch is an explicitly non-deployable diagnostic to isolate output-anchor quality.
"""
from pathlib import Path
import csv
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'outputs/write_value_round1/diagnostics'
V2 = ROOT / 'outputs/key4_effect_v2'
sys.path.insert(0, str(ROOT / 'experiments/key4_effect_round'))
from route import Clip, DISCOVERY, TABLES


def save_csv(name, rows):
    with (OUT / name).open('w') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def opportunity():
    rows = []
    for f in sorted((V2/'long').glob('*/*/age4/timing_and_route.npz')):
        result = json.loads(f.with_name('done.json').read_text())
        ds, scene = f.parents[2].name, f.parents[1].name
        source = result['source_frames']
        stride = (source+319)//320
        ids = np.arange(result['frames'])[64:]
        write = ((ids-8) % stride == 0)
        with np.load(f) as tr:
            latency = tr['model'][64:]*1000
            wall = tr['with_decode'][64:]*1000
            assert np.all(tr['actions'][64:][write] == 'native')
            native = tr['actions'][64:] != 'match'
            matched = tr['actions'][64:] == 'match'
        for scope, mask in [('mandatory',write),('all_full',native)]:
            share = latency[mask].sum()/latency.sum()
            share_with_input = latency[mask].sum()/wall.sum()
            target15 = (1 - (1 - 1/1.5)/share)*latency[mask].mean()
            rows.append(dict(dataset=ds, scene=scene, stride=stride, frames=len(ids), scope=scope,
                n=int(mask.sum()), share_model=float(share), share_with_input=float(share_with_input),
                full_ms=float(latency[mask].mean()), match_ms=float(latency[matched].mean()),
                max_direct_model_speedup=float(1/(1-share)), projected_model_speedup_half_cost=float(1/(1-.5*share)),
                projected_input_speedup_half_cost=float(1/(1-.5*share_with_input)),
                max_full_ms_for_1_5x=float(target15) if target15>=0 else None))
    save_csv('write_opportunity.csv',rows)
    return {row['dataset']:row for row in rows if row['scope']=='mandatory'}


def simulate(c, max_age, mode, trained):
    age = np.zeros(c.n, dtype=int)
    read_anchor=0
    cheap_write=0
    failed=0
    teacher_reanchor=0
    for t in range(1, c.n):
        h = t-read_anchor
        must_write = c.c[t]
        full = h>=max_age or (must_write and mode=='fullwrites')
        if not full and not c.ok[t,h]:
            failed+=1
            full=True
        if full:
            read_anchor=t
        else:
            age[t]=h
            if must_write:
                cheap_write+=1
                if mode=='perfect_anchor':
                    teacher_reanchor+=1
                    read_anchor=t
    i=np.arange(c.n);k=i[:-1]
    # Successive estimates may use distinct (a,t) pairs; Clip assembles the paired RPE.
    j=k,age[:-1],age[1:]
    dep=100*np.where(age,c.dep[i,age],0)
    return dict(
        split=trained,clip=c.name,dataset=c.name.split('-')[0],mode=mode,max_age=max_age,
        n=c.n,full_calls=int((age==0).sum()),cheap_writes=cheap_write,failed=failed,
        oracle_anchor_resets=teacher_reanchor,ate_m=float(np.mean(c.a[i,age])**.5),
        rpe_r_deg=float(np.mean(c.rr[j])**.5),rpe_t_m=float(np.mean(c.tr[j])**.5),depth_vs_native_pct=float(np.mean(dep)),
    )


def assess():
    paths=[(f,'discovery' if f.stem.startswith(DISCOVERY) else 'heldout6') for f in sorted(TABLES.glob('*.npz'))]
    paths += [(f,'discovery') for f in sorted((V2/'train_pairs').glob('*.npz'))]
    paths += [(f,'heldout3_prior') for f in sorted((ROOT/'outputs/key4_effect_round/confirm/pairs').glob('*.npz'))]
    paths += [(f,'heldout3_latest') for f in sorted((V2/'test_pairs').glob('*.npz'))]
    rows=[]
    for p, split in paths:
        c=Clip(p)
        for mode in ('fullwrites','match','perfect_anchor'):
            for gap in (4,6,8):
                rows.append(simulate(c,gap,mode,split))
    save_csv('perfect_memory_replay.csv',rows)
    compare=[]
    for split in ('discovery','heldout6','heldout3_prior','heldout3_latest','all_heldout'):
        values=[r for r in rows if r['split']==split or (split=='all_heldout' and r['split'].startswith('heldout'))]
        base={r['clip']:r for r in values if (r['mode'],r['max_age'])==('fullwrites',4)}
        for mode in ('fullwrites','match','perfect_anchor'):
            for gap in (4,6,8):
                chosen=[r for r in values if (r['mode'],r['max_age'])==(mode,gap)]
                rel=lambda key:float(np.mean([row[key]/base[row['clip']][key] for row in chosen]))
                dif=lambda key:float(np.mean([row[key]-base[row['clip']][key] for row in chosen]))
                compare.append(dict(split=split,mode=mode,max_age=gap,clips=len(chosen),
                    full=int(sum(r['full_calls'] for r in chosen)),cheap_writes=int(sum(r['cheap_writes'] for r in chosen)),
                    fallback=int(sum(r['failed'] for r in chosen)),mean_ate_ratio=rel('ate_m'),mean_rot_ratio=rel('rpe_r_deg'),
                    mean_translation_ratio=rel('rpe_t_m'),mean_depth_delta_pp=dif('depth_vs_native_pct'),
                    worst_ate_ratio=max(row['ate_m']/base[row['clip']]['ate_m'] for row in chosen)))
    save_csv('perfect_memory_summary.csv',compare)
    return compare


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    opportunity()
    for r in assess():
        if r['split']=='all_heldout':
            print({k:round(v,3) if isinstance(v,float) else v for k,v in r.items()})
