import itertools
import json
import math
from pathlib import Path

ROOT = Path('/root/autodl-tmp')
OLD = ROOT/'outputs/lingbot2_training_free'
OUT = ROOT/'outputs/lingbot2_pruning_kitti'
ALLOWED = sorted(set(range(24)) - {0,4,11,17,23})
def read(p):
    return json.loads(p.read_text())
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,indent=2,allow_nan=False))
    tmp.replace(p)
def candidate(blocks,cuts,kind,method='independent'):
    code='_'.join(f'{a:02}-{b:02}' for a,b in cuts)
    return dict(id=f'b{blocks:02}_{code}_{kind}_{method}',blocks=blocks,cuts=cuts,kind=kind,method=method)
def layouts(budget):
    matrices=read(OLD/'cka.json')
    previous=next(r for r in read(OLD/'development_summary.json') if r['candidate']['blocks_removed']==budget)
    control=candidate(budget,previous['candidate']['cuts'],previous['kind'])
    result={control['id']:control}
    # Rank within a segment count. Penalize no layout for having more segments.
    by_count={}
    for stages in itertools.combinations(ALLOWED,budget//2):
        cuts=[]
        for i in stages:
            if cuts and cuts[-1][1]==i-1:cuts[-1][1]=i
            else:cuts.append([i,i])
        n=len(cuts)
        if n not in ((1,2,3,4,6) if budget==12 else (2,3,4)):continue
        if budget==12 and n in (2,3,4) and max(b-a+1 for a,b in cuts)-min(b-a+1 for a,b in cuts)>1:continue
        rank=sum(1-matrices['balanced'][a][b+1] for a,b in cuts)
        by_count.setdefault(n,[]).append((rank,cuts,set(stages)))
    for n,group in sorted(by_count.items()):
        seen=[]
        for _,cuts,ids in sorted(group,key=lambda v:(v[0],v[1])):
            if any(len(ids^prior)<4 for prior in seen):continue
            v=candidate(budget,cuts,'typed')
            result[v['id']]=v
            seen.append(ids)
            if len(seen)>=(2 if budget==12 and n in (2,3,4) else 1):break
    return list(result.values())
