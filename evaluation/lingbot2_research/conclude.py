"""Audit a frozen policy once the new same-machine baseline and all complete sequences are available."""
import json
import time
from pathlib import Path
import numpy as np
from promotion import OUT, BASE, finished, measures

EVAL = BASE.parent

def get(p):return json.loads(p.read_text())

def evaluate(policy):
    datasets={}
    for ds in ['kitti','7scenes','vbr']:
        seqs=[str(p.parent.relative_to(EVAL/'data')) for p in sorted((EVAL/'data'/ds).glob('*/manifest.json'))]
        used=[s for s in seqs if s not in {'kitti/09','7scenes/office'}]
        failed=[s for s in seqs if any(not (OUT/'r1'/v/s/'metrics.json').exists() for v in (policy,'native'))]
        if failed:
            datasets[ds]={'failed':failed}
            continue
        def stats(sequences):
            data=[(measures(OUT/'r1'/policy/s),measures(OUT/'r1/native'/s)) for s in sequences]
            def as_percent(key):
                return 100*(sum(a[key] for a,b in data)/sum(b[key] for a,b in data)-1)
            speed=100*(sum(b['nn']/b['fps'] for a,b in data)/sum(a['nn']/a['fps'] for a,b in data)-1)
            a=np.asarray([pair[0]['ate_m'] for pair in data])
            b=np.asarray([pair[1]['ate_m'] for pair in data])
            idx=np.random.default_rng(42).integers(0,len(data),size=(10000,len(data)))
            ci=np.quantile((a-b)[idx].mean(axis=1),[.025,.975])
            worst=int(np.argmax(a-b))
            return dict(sequences=len(data),fps_gain_percent=speed,ate_m=float(a.mean()),native_ate_m=float(b.mean()),
                        ate_change_percent=as_percent('ate_m'),rpe_translation_change_percent=as_percent('rpe_translation_m'),
                        rpe_rotation_change_percent=as_percent('rpe_rotation_deg'),bootstrap_mean_ate_delta_m=ci.tolist(),
                        worst_ate_delta_m=float((a-b)[worst]),worst_sequence=sequences[worst],
                        f1_point_change=float(np.mean([x['f1']-y['f1'] for x,y in data])) if ds=='7scenes' else None)
        datasets[ds]=dict(all=stats(seqs),excluding_dev=stats(used))
    passed=all('excluding_dev' in v and (x:=v['excluding_dev'])['fps_gain_percent']>=5 and x['ate_change_percent']<=5
               and x['rpe_translation_change_percent']<=10 and x['rpe_rotation_change_percent']<=15
               and (x['f1_point_change'] is None or x['f1_point_change']>=-1) for v in datasets.values())
    return dict(policy=policy,all_heldout_dataset_thresholds_met=passed,datasets=datasets)

def main():
    while not (OUT/'freeze.json').exists():time.sleep(30)
    freeze=get(OUT/'freeze.json')
    policies=['shadow.bracket_se3','quant.bracket_se3']
    if freeze.get('policy') and freeze['policy'] not in policies:policies.append(freeze['policy'])
    seqs=[str(p.parent.relative_to(EVAL/'data')) for p in (EVAL/'data').glob('*/*/manifest.json')]
    for policy in policies:
        while not all(finished(v,s) for s in seqs for v in (policy,'native')):time.sleep(30)
        result=evaluate(policy)
        (OUT/('validation_'+policy+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
