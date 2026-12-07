from collections import Counter
from pathlib import Path
import csv,json,math
from policy import FULL,SHALLOW,MIDDLE,DEEP,RULES,groups,visibility
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/write_value_round1/coherence/stability'

def layer_counts(masks,active):
    # Three groups of 8 always share a mask.
    return tuple(sum(bool(masks.get(t,FULL)&(1<<i)) for t in active) for i in (0,8,16))

def run():
    max_suite=1023;anchor=8;window=64;old={};nchecked=0;strict_diffs=0
    for n in range(anchor,max_suite+1):
        lo,pairs=groups(n,anchor,window);active=list(range(anchor))+list(range(lo,n+1))
        # Independent reconstruction of complete absolute pairs. Current read n is never removed.
        eligible=[(t,t+1) for t in range(lo,n-1) if (t-anchor)%2==0]
        assert list(pairs)==[p[0] for p in eligible]
        slots=2*len(eligible);single=set(active)-{v for p in eligible for v in p}
        exp_total=len(active)*24-16*len(eligible);by={}
        for rule in RULES:
            m=visibility(n,anchor,window,rule);by[rule]=m
            assert not set(m)&single and set(m)<=set(active)
            counts=layer_counts(m,active);assert sum(counts)*8==exp_total,(n,rule,counts,exp_total)
            if 'whole' not in rule:
                assert counts==(len(active),len(active)-len(eligible),len(active)-len(eligible))
            if n>anchor:
                common=set(pairs)&set(groups(n-1,anchor,window)[1]);temporal,alloc,phase=rule.split('_')
                for t in common:
                    vv=[m.get(i,FULL) for i in (t,t+1)];prev=[old[rule].get(i,FULL) for i in (t,t+1)]
                    if alloc!='whole':
                        assert (vv==prev if temporal=='steady' else vv==prev[::-1]),(n,rule,t)
                    else:
                        g=t-(t-anchor)%6
                        if g>=lo and g+5<n-1 and g>=groups(n-1,anchor,window)[0]:
                            vals=[m.get(i,FULL) for i in range(g,g+6)];was=[old[rule].get(i,FULL) for i in range(g,g+6)]
                            assert (vals==was if temporal=='steady' else sum(a!=b for a,b in zip(vals,was))==4)
            nchecked+=1
        for temporal in ('steady','flip'):
            for t0,t1 in eligible:
                for t in (t0,t1):
                    for layer in (8,16):
                        assert all(sum(bool(by[f'{temporal}_{group}_{ph}'].get(t,FULL)&(1<<layer)) for ph in range(2))==1 for group in ('aligned','split'))
                    g=t-(t-anchor)%6
                    if g>=lo and g+5<n:
                        assert sum(by[f'{temporal}_whole_{ph}'].get(t,FULL)==FULL for ph in range(3))==2
                    else:
                        assert len({by[f'{tm}_whole_{ph}'].get(t,FULL) for tm in ('steady','flip') for ph in range(3)})==1
        old=by
    (OUT/'quota_check.json').write_text(json.dumps(dict(count_min=anchor,count_max=max_suite,tested_policies=len(RULES),policy_clock_checks=nchecked,all_layer_budgets_equal_for_aligned_split=True,whole_total_equal_at_every_clock=True,age_phase_marginals_exact=True,identical_boundary_singletons=True,steady_pair_switches=0,flip_pair_switches_every_new_commit=True,whole_complete_six_steady_switches=0,whole_complete_six_flip_each_step_changes_four_of_six=True),indent=2))
if __name__=='__main__':run()
