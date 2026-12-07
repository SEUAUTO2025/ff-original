"""Factorized equal-cost upper bound for write-depth allocation on four same-sequence interventions."""
from pathlib import Path
from itertools import combinations
import json, csv
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/write_value_round1/prefix'

def cost(v): return float(np.mean(np.asarray(v)@np.array([1.,1.,4.])))

def evaluate():
    gate=json.loads((OUT/'frozen.json').read_text());rows=[]
    for kind in ['diagnostic','natural']:
        for path in sorted((OUT/kind).glob('*.json')):
            clips=json.loads(path.read_text());n=len(clips);assert n==4
            base=np.array([cost(r['errors']['none']) for r in clips]);first16=np.array([cost(r['errors']['no_deep']) for r in clips]);fixed=np.array([cost(r['errors']['shallow']) for r in clips]);saved=base-first16
            candidates=list(combinations(range(n),2))
            true=np.array([base.sum()-saved[list(ids)].sum() for ids in candidates]);base_score=true.mean()/n
            make=lambda ix:(base.sum()-saved[list(ix)].sum())/n/base_score
            preds=[]
            for key,rule in [('pred',gate),('absolute_pred',gate['absolute'])]:
                x=[float(np.clip((np.array(r['features'])-rule['mean'])/rule['std'],-4,4)@rule['coef']) if r['features'] is not None else float('-inf') for r in clips];preds.append(make(np.argsort(-np.array(x),kind='stable')[:2]))
            split='development' if clips[0]['seq'] in ('kitti/09','7scenes/chess','vbr/diag_train0_processed_aligned') else 'holdout'
            rows.append(dict(split=split,kind=kind,seq=clips[0]['seq'],eligible=sum(r['features'] is not None for r in clips),fixed8=fixed.mean()/base_score,random=1.,oracle=true.min()/n/base_score,anti_oracle=true.max()/n/base_score,frozen_score_sort=preds[0],frozen_abs_sort=preds[1],max_saved=max(saved),min_saved=min(saved)))
    with (OUT/'budget_upper.csv').open('w') as f:
        wr=csv.DictWriter(f,list(rows[0]));wr.writeheader();wr.writerows(rows)
    return rows
if __name__=='__main__':evaluate()
