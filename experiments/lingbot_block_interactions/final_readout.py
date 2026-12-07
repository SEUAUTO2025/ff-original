"""Aggregate paired timings, direct dense geometry and the decision rule on frozen layouts."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean,median

import numpy as np

from select_layouts import CONFIRM, OUT, persisted, scales


def load_csv(filename):
    with (OUT/filename).open() as f:
        return list(csv.DictReader(f))


def table(filename,rows):
    if not rows:return
    with (OUT/filename).open('w') as f:
        writer=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def timing():
    by_scene=[];acc=defaultdict(list)
    for sc in CONFIRM:
        for rep in (0,1):
            path=OUT/'timing'/sc/f'rep{rep}.npz'
            with np.load(path) as d:
                assert len(d['ids'])==96 and d['seconds'].shape==(96,len(d['arms'])) and (d['seconds']>0).all()
                for j,a in enumerate(d['arms']):
                    sec=d['seconds'][:,j]
                    k=d['keys']
                    by_scene.append(dict(scene=sc,arm=str(a),rep=rep,frames=len(sec),fps=len(sec)/sec.sum(),
                                         ordinary_ms=1000*sec[~k].mean(),key_ms=1000*sec[k].mean(),
                                         total_seconds=sec.sum()))
                    acc[str(a)].append((rep,sec.sum(),len(sec)))
    table('runtime_per_scene.csv',by_scene)
    result={}
    for a,rows in acc.items():
        assert len(rows)==len(CONFIRM)*2
        result[a]={'fps':float(sum(n for _,t,n in rows)/sum(t for _,t,n in rows)),
                   'rep_fps':[float(sum(n for r,t,n in rows if r==i)/sum(t for r,t,n in rows if r==i)) for i in (0,1)]}
    return result


def main():
    selection=json.loads((OUT/'layout_selection.json').read_text())
    arms=selection['by_budget']
    rows=load_csv('dense_quality.csv')
    lookup={(r['scene'],r['arm']):r for r in rows}
    runtime=timing()
    riskby=defaultdict(dict)
    for (s,a),row in lookup.items():
        ref=lookup[(s,'native')]
        assert int(row['n'])==96 and row['keys']==ref['keys']
        values=[max(0.,(float(row[k+'_ordinary'])-float(ref[k+'_ordinary']))/unit)
                for k,unit in scales(s).items()]
        riskby[a][s]=mean(values)
    models={'native':[]}
    for k,p in arms.items():
        for b in p.values():
            models['-'.join(f'b{i:02d}' for i in b)]=b
    summaries=[];per_dataset=[];pairs={}
    for a,b in models.items():
        assert set(riskby[a])==set(CONFIRM)
        summaries.append(dict(arm=a,blocks=json.dumps(b),fps=runtime[a]['fps'],
                              speedup=runtime[a]['fps']/runtime['native']['fps'],risk=mean(riskby[a].values()),
                              fps_repetitions=runtime[a]['rep_fps']))
        for ds in ('kitti','vbr','7scenes'):
            sc=[s for s in CONFIRM if s.startswith(ds+'/')]
            stats=dict(dataset=ds,arm=a,scenes=len(sc),risk=mean(riskby[a][s] for s in sc))
            for key in ('fixed_anchor_ate_m','adjacent_rpe_rot_deg','adjacent_rpe_trans_m',
                        'covis_cm_ordinary','gt_depth_absrel_pct_ordinary'):
                if all(lookup[s,a].get(key) for s in sc):
                    stats[key]=mean(float(lookup[s,a][key]) for s in sc)
            per_dataset.append(stats)
    for k,p in arms.items():
        a,b=['-'.join(f'b{i:02d}' for i in p[m]) for m in ('single','interaction')]
        ar,br=[mean(riskby[arm].values()) for arm in (a,b)]
        sa,sb=[runtime[arm]['fps'] for arm in (a,b)]
        wins=[s for s in CONFIRM if riskby[a][s]>riskby[b][s]]
        imp=(ar-br)/ar if ar else 0.
        pairs[k]=dict(single=a,interaction=b,single_risk=ar,interaction_risk=br,
                      relative_reduction=imp,time_ratio=sa/sb,same_runtime=abs(sa/sb-1)<=.03,
                      winning_scenes=wins,passed=bool(a!=b and abs(sa/sb-1)<=.03 and imp>=.10
                                                     and len(wins)>=4 and len({s.split('/')[0] for s in wins})>=2),
                      scene_risk={s:{'single':riskby[a][s],'interaction':riskby[b][s]} for s in CONFIRM})
    table('runtime_quality.csv',summaries); table('dense_by_dataset.csv',per_dataset)
    persisted(OUT/'dense_decision.json',pairs)
    return summaries,pairs,per_dataset


if __name__=='__main__':
    main()
