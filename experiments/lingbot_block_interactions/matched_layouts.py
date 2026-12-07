"""Predeclared diagnostic where singleton risks are close and ranking directions disagree."""
import argparse
import json
from pathlib import Path
from statistics import mean

from select_layouts import CONFIRM, DEVELOP, OUT, persisted, read_tables, scene_risk


def freeze(out):
    main=json.loads((out/'layout_selection.json').read_text())
    pool=sorted([r for r in main['candidate_scores'] if len(r['blocks'])==4],
                key=lambda r:(r['single'],r['blocks']))[:50]
    choices=[]
    for h in pool:
        for l in pool:
            if h['blocks']==l['blocks'] or h['single']>l['single']:
                continue
            if l['single']-h['single']>.05*(h['single']+l['single'])/2:
                continue
            gap=h['interaction']-l['interaction']
            if gap>0:
                choices.append((-gap,h['blocks'],l['blocks'],h,l))
    if choices:
        _,_,_,h,l=min(choices)
        result={'high_predicted':h,'low_predicted':l}
        tasks=[h['blocks'],l['blocks']]
    else:
        result={'reason':'No eligible contrast'}
        tasks=[]
    persisted(out/'matched_freeze.json',result,True)
    persisted(out/'matched_layouts.json',tasks,True)
    print('matched candidates',tasks)


def assess(out):
    spec=json.loads((out/'matched_freeze.json').read_text())
    if 'reason' in spec:
        return
    h,l=[tuple(spec[k]['blocks']) for k in ('high_predicted','low_predicted')]
    results={}
    for group,scenes in [('dev',DEVELOP),('confirm',CONFIRM)]:
        db=read_tables(out,scenes,{'native','multi'})
        by_scene={s:{'high_predicted':scene_risk(db,s,h),'low_predicted':scene_risk(db,s,l)} for s in scenes}
        results[group]={'scenes':by_scene,'wins_low':sum(v['low_predicted']<v['high_predicted'] for v in by_scene.values()),
                        **{k:mean(v[k] for v in by_scene.values()) for k in ('high_predicted','low_predicted')}}
    persisted(out/'matched_results.json',results)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['freeze','assess'])
    p.add_argument('--out',type=Path,default=OUT)
    a=p.parse_args()
    {'freeze':freeze,'assess':assess}[a.stage](a.out)
