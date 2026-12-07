"""Descriptive finite-bank oracle, for attribution only. Never used to change a held-out schedule."""
import json,csv
from collections import Counter
import numpy as np
from report import load,O,vec,mean,KEYS

def main():
    rows=load(O/'holdout.csv');results=[]
    for H in (6,8):
        for c in [r for r in rows if r['H']==H and r['mode']=='clock']:
            entries=[r for r in rows if r['clip']==c['clip'] and r['H']==H and r['nfull']==c['nfull'] and r['mode'] in ('random','early','late','clock')]
            distinct=list({r['mask']:r for r in entries}.values())
            all_delta=np.stack([vec(r)/vec(c) for r in distinct])
            candidates=(all_delta[:,1]<=1.02)&(all_delta[:,-1]<=1.02)
            score=np.max(all_delta[:,[3,4]],axis=1)
            ix=np.argmin(np.where(candidates, score, np.inf))
            results.append(dict(H=H,clip=c['clip'],scene=c['scene'],calls=c['nfull'],choices=len(distinct),
                                feasible=int(candidates.sum()),strict_win=bool(score[ix]<.97),
                                chosen=distinct[ix]['mode']+'_'+str(distinct[ix]['seed']),
                                **dict(zip(KEYS,all_delta[ix]))))
    with (O/'opportunity.csv').open('w') as f:
        w=csv.DictWriter(f,results[0]);w.writeheader();w.writerows(results)
    lines=['','## Retrospective upper-bound diagnostic','','For each holdout window we selected, using its ground truth after all policies were frozen, the best member of clock, always-early, always-late and 48 random scheduled variants at the exact clock call count. The criterion minimizes the worse of translation/rotation RPE ratios with common ATE and depth <=1.02x. This optimistic selection covers a finite sampled schedule bank; it is not a deployable policy or a bound on every possible schedule.','']
    for H in (6,8):
        x=[r for r in results if r['H']==H];a=[d for d in x if d['choices']>1];b=[d for d in a if d['strict_win']]
        ls=sorted(set(r['scene'] for r in b))
        txt=f'- Period {H}: {len(a)}/{len(x)} windows contain multiple same-cost routes in the sampled bank. Of these, {len(b)}/{len(a)} have a schedule with both RPEs at least 3% lower while preserving ATE and depth within 2%. Qualifying windows span {len(ls)} scenes.'
        lines.append(txt)
    source=(O/'report.md').read_text().split('\n## Retrospective upper-bound diagnostic')[0].rstrip()
    (O/'report.md').write_text(source+'\n'+'\n'.join(lines)+'\n')
    print('\n'.join(lines[-2:]))
if __name__=='__main__':main()
