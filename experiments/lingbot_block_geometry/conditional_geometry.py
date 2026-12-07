"""Within-block geometric heterogeneity and matched directional-residual contrasts."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/lingbot_block_geometry'
SCORES = ('gt_key_rot_delta_deg','rotation_shift_deg','gt_key_trans_delta_m',
          'gt_depth_absrel_delta_pp','covis_delta_cm')


def write(name, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    target = OUT/name
    tmp = target.with_suffix('.tmp')
    with tmp.open('w') as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(target)


def candidates(ages, hist, norms, direction):
    # The greedy order uses only the two traces, never output differences.
    pairs = []
    for i in range(len(hist)):
        for j in range(i):
            if ages[i] != ages[j] or not 0 < abs(hist[i]-hist[j]) <= 8:
                continue
            ratio = max(norms[i],norms[j]) / min(norms[i],norms[j])
            if ratio <= 1.05 and direction[i] != direction[j]:
                a,b = (i,j) if direction[i] < direction[j] else (j,i)
                pairs.append((direction[b]-direction[a], -ratio, a,b))
    used = set()
    for gap, _, a,b in sorted(pairs, reverse=True):
        if a not in used and b not in used:
            used.update((a,b))
            yield a,b,gap


def main():
    source = OUT/'per_frame.csv'
    with source.open() as f:
        records = list(csv.DictReader(f))
    joined, rates, paired, summaries = [], [], [], []
    for scene in sorted({r['scene'] for r in records}):
        folder = OUT/'runs/clips/native'/scene
        meta = json.loads((folder/'meta.json').read_text())
        group = meta['group']
        with np.load(folder/'directions.npz') as d, np.load(folder/'trace.npz') as t:
            dids = d['ids']; keys=dids[d['key'].astype(bool)]
            assert np.array_equal(d['blocks'],t['blocks'])
            for column,block in enumerate(t['blocks']):
                selected=sorted([r for r in records if r['scene']==scene and int(r['block'])==block and not int(r['is_key'])],key=lambda r:int(r['raw_id']))
                if not selected:
                    continue
                ids=np.asarray([int(r['raw_id']) for r in selected])
                refs=keys[np.searchsorted(keys,ids)-1]
                assert np.array_equal(refs,[int(r['reference_id']) for r in selected])
                mu=d['mu'][:,column,:].astype(float)
                mu /= np.maximum(np.linalg.norm(mu,axis=1,keepdims=True), 1e-12)
                direction = 1 - (mu[np.searchsorted(dids,ids)] * mu[np.searchsorted(dids,refs)]).sum(1)
                incoming = t['metrics'][np.searchsorted(t['ids'],ids),column]
                fi = list(t['fields']).index('patch_rel_rms')
                norm = incoming[:,fi]
                age=ids-refs
                hist=np.asarray([int(r['history_count']) for r in selected])
                obs={k:np.array([float(r[k]) for r in selected]) for k in SCORES if selected[0].get(k,'') != ''}
                label=dict(group=group,scene=scene,block=int(block))
                for i,r in enumerate(selected):
                    joined.append(dict(**label,raw_id=ids[i],reference_id=refs[i],age=age[i],
                        history_count=hist[i],patch_rel_rms=norm[i],direction_distance=direction[i],
                        **{k:v[i] for k,v in obs.items()}))
                rot=obs['gt_key_rot_delta_deg']
                for multiplier in (.5,1.,2.):
                    row=dict(**label,threshold_multiplier=multiplier,n=len(ids),
                        rot_small=int((abs(rot)<=.1*multiplier).sum()),
                        rot_worse=int((rot>=.3*multiplier).sum()),
                        rot_better=int((rot<=-.3*multiplier).sum()),
                        rot_p10=np.quantile(rot,.1),rot_median=np.median(rot),rot_p90=np.quantile(rot,.9),
                        trans_median_m=np.median(obs['gt_key_trans_delta_m']))
                    if 'covis_delta_cm' in obs:
                        cov,dep=obs['covis_delta_cm'],obs['gt_depth_absrel_delta_pp']
                        valid=np.isfinite(cov)&np.isfinite(dep)
                        row.update(surface_n=int(valid.sum()),
                            surface_small=int((valid&(abs(cov)<=.5*multiplier)&(abs(dep)<=.5*multiplier)).sum()),
                            surface_worse=int((valid&((cov>=2*multiplier)|(dep>=2*multiplier))).sum()),
                            surface_d_median_cm=float(np.nanmedian(cov)),gt_depth_d_median_pp=float(np.nanmedian(dep)))
                    rates.append(row)
                pairs = list(candidates(age,hist,norm,direction))
                result=dict(**label,n=len(ids),matched=len(pairs))
                for k,values in obs.items():
                    valid=np.isfinite(values)
                    if valid.sum()>2:
                        result[k+'_rho']=float(spearmanr(direction[valid],values[valid]).statistic)
                    ds=[values[b]-values[a] for a,b,_ in pairs if valid[a] and valid[b]]
                    if ds:
                        result[k+'_paired_median']=float(np.median(ds))
                        result[k+'_positive']=sum(float(x)>0 for x in ds)/len(ds)
                summaries.append(result)
                for a,b,gap in pairs:
                    pair=dict(**label,low_id=int(ids[a]),high_id=int(ids[b]),age=int(age[a]),
                          low_history=hist[a],high_history=hist[b],low_rms=norm[a],high_rms=norm[b],
                          low_direction=direction[a],high_direction=direction[b],direction_gap=gap)
                    for k,values in obs.items():
                        pair['low_'+k],pair['high_'+k]=values[a],values[b]
                    paired.append(pair)
    write('conditional_frames.csv',joined)
    write('harm_by_clip.csv',rates)
    write('direction_pairs.csv',paired)
    write('direction_by_clip.csv',summaries)
    print(f'{len(summaries)} clip-block conditions; {len(paired)} within-condition pairs')


if __name__=='__main__':
    main()
