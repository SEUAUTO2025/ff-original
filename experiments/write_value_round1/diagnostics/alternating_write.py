"""Modulate the *cost* at known Age4 write events, keeping Age4's native refresh clock.
The renderer matches to its most recent native anchor in the causal variant. The
neural reader sees perfect teacher writes in both cases. Cheap-writer overhead is
unknown and is not elided from the break-even estimates.
"""
from feasibility import OUT, ROOT, V2, TABLES, DISCOVERY, Clip, np, save_csv, opportunity
import csv


def score(c,age):
    i=np.arange(c.n); k=i[:-1]; j=k,age[:-1],age[1:]
    return dict(ate=float(np.mean(c.a[i,age])**.5),tr=float(np.mean(c.tr[j])**.5),rot=float(np.mean(c.rr[j])**.5),dep=float(100*np.mean(np.where(age,c.dep[i,age],0))))


def route(c,period,oracle):
    ages=np.zeros(c.n,dtype=int); anchor=clock=0; light=failed=0
    for t in range(1,c.n):
        due=t-clock>=4
        if c.c[t]:
            ordinal=(c.i[t]-8)//c.stride
            want_light=ordinal%period!=0
            due=not want_light
        else:
            want_light=False
        gap=t-anchor
        if gap>12: due=True
        if not due and not c.ok[t,gap]:
            failed+=1;due=True
        if due:
            clock=anchor=t
        else:
            ages[t]=gap
            if want_light:
                light+=1;clock=t
                if oracle:anchor=t
    return dict(**score(c,ages),full=int((ages==0).sum()),light=light,fallback=failed)


def execute():
    profiles=opportunity()
    paths=[(f,'discovery' if f.stem.startswith(DISCOVERY) else 'heldout6') for f in sorted(TABLES.glob('*.npz'))]
    paths += [(f,'discovery') for f in sorted((V2/'train_pairs').glob('*.npz'))]
    paths += [(f,'heldout3_prior') for f in sorted((ROOT/'outputs/key4_effect_round/confirm/pairs').glob('*.npz'))]
    paths += [(f,'heldout3_latest') for f in sorted((V2/'test_pairs').glob('*.npz'))]
    rows=[]
    for path, split in paths:
        c=Clip(path);base=route(c,1,False)
        for k in [1,2,3,4]:
            for oracle in [False,True] if k>1 else [False]:
                q=route(c,k,oracle)
                rows.append(dict(clip=c.name,split=split,ds=c.name.split('-')[0],stride=c.stride,k=k,oracle=oracle,n=c.n,**q))
    save_csv('alternating_write.csv',rows)
    summary=[]
    for split in ('discovery','heldout6','heldout3_prior','heldout3_latest','all_heldout'):
        rr=[r for r in rows if r['split']==split or (split=='all_heldout' and r['split'].startswith('heldout'))]
        baseline={r['clip']:r for r in rr if r['k']==1}
        for k in [1,2,3,4]:
            for oracle in [False,True] if k>1 else [False]:
                group=[r for r in rr if (r['k'],r['oracle'])==(k,oracle)]
                ratio=lambda name:float(np.mean([r[name]/baseline[r['clip']][name] for r in group]))
                delta=lambda name:float(np.mean([r[name]-baseline[r['clip']][name] for r in group]))
                gross=full_cost=0
                for r in group:
                    b=baseline[r['clip']]; profile=profiles[r['ds']]
                    difference=profile['full_ms']-profile['match_ms']
                    full_cost+=profile['match_ms']*r['n']+difference*b['full']+profile['match_ms']*b['fallback']
                    gross+=(b['full']-r['full'])*difference+(b['fallback']-r['fallback'])*profile['match_ms']
                light=sum(r['light'] for r in group)
                def remaining_ms(target):
                    return (gross-full_cost*(1-1/target))/light if light else None
                summary.append(dict(split=split,k=k,oracle=oracle,clips=len(group),full=sum(r['full'] for r in group),light=light,
                    fallback=sum(r['fallback'] for r in group),ate=ratio('ate'),rot=ratio('rot'),tr=ratio('tr'),dep_pp=delta('dep'),
                    worst_ate=max(r['ate']/baseline[r['clip']]['ate'] for r in group),
                    estimated_incremental_break_even_ms=remaining_ms(1),estimated_incremental_budget_for_1_2x_ms=remaining_ms(1.2)))
    save_csv('alternating_summary.csv',summary)
    return summary

if __name__=='__main__':
    for r in execute():
        if r['split']=='all_heldout':print(r)
