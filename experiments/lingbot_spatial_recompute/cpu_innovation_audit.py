"""Recoverable temporal stage error at fixed sampled patch budgets, no model inference."""
import csv
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / 'outputs/lingbot2_training_free'
MAPS = ROOT / 'outputs/lingbot2_differential'
OUT = ROOT / 'outputs/lingbot_spatial_recompute/cpu_innovation'
STAGES = [(5, 10), (12, 16), (18, 22)]
ANCHOR = torch.arange(12, 26, 4).repeat_interleave(3)
TARGET = ANCHOR + torch.tensor([1, 2, 3]).repeat(4)


def design(change):
    compact = change[..., ::4]
    shared = torch.cat((compact[:, 0, ::8], compact[:, 1:5, ::8].mean(1),
                        compact[:, 5:, ::8].mean(1)), -1)
    return torch.cat((compact[:, 5:], shared[:, None].expand(-1, compact.shape[1]-5, -1)), -1)


def rms(x):
    return x.square().mean(-1).sqrt()


def audit(h, start, end, weights, clip):
    x, a, b = [h[start, ids].float() for ids in (TARGET, ANCHOR, ANCHOR-4)]
    y, ay, by = [h[end + 1, ids].float() for ids in (TARGET, ANCHOR, ANCHOR-4)]
    q = (x-a)[:, 5:]
    q1 = (a-b)[:, 5:]
    hidden_delta = (y-x)[:, 5:] - (ay-a)[:, 5:]
    past_delta = (ay-a)[:, 5:] - (by-b)[:, 5:]
    left, right = weights
    pred = (design(x-a) @ left) @ right
    predpast = (design(a-b) @ left) @ right
    err = (hidden_delta - pred).square().sum(-1)
    surprise = rms(past_delta - predpast)
    qnorm = rms(q)
    hist = rms(q1).clamp_min(1.e-4)
    ratio = qnorm / hist
    scores = {
        'motion': qnorm,
        'centered_motion': rms(q - q.mean(1, keepdim=True)),
        'cosine_change': 1 - torch.nn.functional.cosine_similarity(x[:, 5:], a[:, 5:], dim=-1),
        'predicted_delta': rms(pred),
        'past_surprise': surprise,
        'past_surprise_per_motion': surprise * ratio,
        'secant_disagreement': surprise * ((q*q1).mean(-1) / hist.square()).abs(),
        'reverse_motion': -qnorm,
        'oracle_error': err,
    }
    # Spatial permutation leaves each frame's score distribution intact.
    # Average over fixed random permutations, independent of the teacher error.
    rng = np.random.default_rng(321 + 1000*clip + start)
    perms = torch.from_numpy(np.stack([rng.permutation(q.shape[1]) for _ in range(32)]))
    records = []
    for j, (target, anchor) in enumerate(zip(TARGET.tolist(), ANCHOR.tolist())):
        denominator = err[j].sum().item()
        for budget in (2,4):
            gains = {'uniform_random_expectation': budget / err.shape[1]}
            for label, s in scores.items():
                chosen = torch.topk(s[j], budget).indices
                gains[label] = err[j, chosen].sum().item() / max(1.e-12, denominator)
            for label in ('motion','past_surprise_per_motion','oracle_error'):
                chosen = torch.topk(scores[label][j], budget).indices
                gains['shuffle_'+label] = err[j, perms[:, chosen]].sum(1).mean().item() / max(1.e-12, denominator)
            for label, gain in gains.items():
                records.append(dict(start=start,end=end,target=target,anchor=anchor,lag=target-anchor,budget=budget,
                                    selected_by=label,captured_fraction=gain,base_summed_squared_error=denominator))
    return records


def pooled(data):
    # Balanced within a scene first, then across scenes and source datasets.
    scenes=defaultdict(list)
    for r in data:
        scenes[(r['dataset'], r['scene'])].append(r['captured_fraction'])
    per_dataset=defaultdict(list)
    for (ds, _), vals in scenes.items():
        per_dataset[ds].append(float(np.mean(vals)))
    return {ds:float(np.mean(vals)) for ds,vals in per_dataset.items()}


def paired_scene_stats(rows, baseline):
    scenes = defaultdict(list)
    for r in rows:
        scenes[(r['dataset'],r['scene'])].append(r['captured_fraction'] - baseline)
    sources = defaultdict(list)
    for (ds, _), vals in scenes.items():
        sources[ds].append(float(np.mean(vals)))
    # Each scene is a resampling unit. Within-source bootstrap precedes source macro averaging.
    rng = np.random.default_rng(12617)
    draws = np.mean([rng.choice(values, (10000,len(values)), replace=True).mean(1)
                     for values in sources.values()], axis=0)
    return dict(delta_vs_random_expectation_95ci=list(np.percentile(draws,[2.5,97.5])),
                scenes_above_random=sum(np.mean(v)>0 for v in scenes.values()).item(),
                num_scenes=len(scenes))


def main():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    labels=json.loads((ARCHIVE/'manifest.json').read_text())['calibration']
    fit=json.loads((MAPS/'teacher_audit.json').read_text())
    train={(labels[i]['dataset'],labels[i]['scene']) for i in fit['training_clips']}
    held={(labels[i]['dataset'],labels[i]['scene']) for i in fit['heldout_clips']}
    assert not train & held
    weights=torch.load(MAPS/'maps.pt',map_location='cpu',weights_only=True)
    records=[]
    for idx in fit['heldout_clips']:
        h=torch.load(ARCHIVE/'features'/f'{idx:03}.pt',weights_only=True,map_location='cpu',mmap=True)
        for start,end in STAGES:
            for row in audit(h,start,end,weights[start,end,'patch','temporal'],idx):
                records.append(dict(clip=idx,dataset=labels[idx]['dataset'],scene=labels[idx]['scene'],**row))
    with (OUT/'heldout.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    groups=defaultdict(list)
    for row in records:
        groups[row['start'],row['end'],row['budget'],row['selected_by']].append(row)
    agg=[]
    for (start,end,budget,by),rows in groups.items():
        ds=pooled(rows)
        agg.append(dict(start=start,end=end,budget=budget,selected_by=by,macro_fraction=np.mean(list(ds.values())),by_source=ds,**paired_scene_stats(rows,budget/16)))
    protocol=dict(resolution=[512,288],sampled_patches=16,heldout_scenes=len(held),heldout_clips=len(fit['heldout_clips']),
         frames_per_clip=len(TARGET),relative_error='fraction of within-frame summed teacher-forced patch stage MSE removed when selected post-stage patch vectors are replaced exactly',
         source='archived persistent native full-frame outputs; each stage measured in isolation; targets lags 1/2/3 from simulated anchors 12/16/20/24; lower-rank transition fit excludes these scenes; not pose, not a speed estimate; previous key response available at each ranking time',scores=agg)
    (OUT/'summary.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print('heldout scenes/clips, frames', len(held),len(fit['heldout_clips']),len(TARGET)*len(fit['heldout_clips']))
    for r in agg:
        if r['budget']==4: print(r['start'],r['selected_by'],round(r['macro_fraction'],4),{k:round(v,3) for k,v in r['by_source'].items()})


if __name__=='__main__':
    main()
