"""Independent exhaustive tiny-route validation + legacy real-clip parity.

Run with OPENBLAS_NUM_THREADS=1 python experiments/key4_refresh_value/test_split_dp.py.
No GPU, mutating writes to archives or reuse of new DP transition/score functions.
"""
from pathlib import Path
from collections import defaultdict
import argparse
import numpy as np
from metrics import summarize_pose,teacher_scale
from solve import Replay

ROOT=Path(__file__).resolve().parents[2]


def synthetic(seed=4):
    """Includes a failed pair, a forced commit with/without refresh, g+1 boundary."""
    n,g=9,3
    rng=np.random.default_rng(seed)
    def pose(i,noisy):
        theta=.05*i+.002*i*i+(rng.normal(0,.06) if noisy else 0)
        xyz=np.array([i,.1*i*i,.02*i**2.3])+(rng.normal(0,.15,3) if noisy else 0)
        p=np.eye(4);p[:3,:3]=[[np.cos(theta),-np.sin(theta),0.],[np.sin(theta),np.cos(theta),0.],[0.,0.,1.]];p[:3,3]=xyz
        return p
    nat=np.stack([pose(i,True) for i in range(n)])
    gt=np.stack([pose(i,False) for i in range(n)])
    m=np.full((n,g+1,4,4),np.nan);ok=np.zeros((n,g+1),bool)
    dep=np.full((n,g+1),np.nan)
    for i in range(n):
        m[i,0]=nat[i];ok[i,0]=1;dep[i,0]=0.
        for age in range(1,min(g,i)+1):
            if (i,age) in ((2,2),(5,1),(6,3)):continue
            m[i,age]=pose(i,True);ok[i,age]=1;dep[i,age]=.12*rng.random()
    c=np.array([False,False,False,True,False,False,False,True,False])
    regular=np.array([True,False,False,False,True,False,False,True,False])
    return dict(ids=np.arange(63,63+n),commit=c,regular=regular,gt_pose=gt,native_pose=nat,match_pose=m,ok=ok,depth_rel=dep)


def brute(d,split):
    nat,gt=d['native_pose'],d['gt_pose'];g=d['ok'].shape[1]-1
    n=len(nat);costs=defaultdict(list);scale=teacher_scale(nat,gt)
    def dfs(i,anchor,paid,poses,total_depth,acts):
        if i==n:
            m=summarize_pose(np.stack(poses),gt,scale,native_poses=nat)
            vector=[m['ate_common_m']**2,m['rpe_rotation_deg']**2,m['rpe_translation_m']**2,total_depth/n]
            costs[paid].append((vector,acts))
            return
        def act(a,k,j,p,z=0):
            dfs(i+1,a,paid+k,poses+[p],total_depth+z,acts+j)
        if d['commit'][i]:
            a=i if d['regular'][i] else anchor
            act(a,0,'C',nat[i]);return
        gap=i-anchor
        if gap<=g and d['ok'][i,gap]:
            act(anchor,0,'M',d['match_pose'][i,gap],d['depth_rel'][i,gap])
        act(i,1,'S',nat[i])
        if split and gap<=g:act(anchor,1,'K',nat[i])
    dfs(1,0,0,[nat[0]],0.,'0')
    return costs


def field(row,key):
    return row[key] if isinstance(row,dict) else getattr(row,key)


def legacy(d):
    l=Replay(d); f=l.report(l.fixed())
    vec=np.array([f['ate_common_m']**2,f['rpe_rotation_deg']**2,f['rpe_translation_m']**2,f['depth_teacher_absrel_pct']/100])
    assert min(vec)>1e-12,vec
    return l,f,vec


def verify_short(seed):
    from split_dp import SplitDP
    d=synthetic(seed);_,_,norm=legacy(d); solver=SplitDP(d)
    tested=0;hitkeep=0
    for split in (False,True):
        table=brute(d,split)
        for w in [[1,1,1,1],[0,1,0,0],[0,0,1,0],[1,0,0,1]]:
            got=solver.frontier(split=split,weights=tuple(w),max_paid=len(d['ids'])-1)
            assert set(got)==set(table),(got.keys(),table.keys())
            for b, options in table.items():
                arr=np.array([v for v,a in options]);scores=(arr/norm)@np.array(w)/sum(w)
                target=float(scores.min()); pred=float(field(got[b],'score'))
                np.testing.assert_allclose(pred,target,rtol=3e-8,atol=3e-10,err_msg=f'seed={seed}, split={split}, paid={b}, weights={w}')
                if split and all('K' in a for (v,a),s in zip(options,scores) if np.isclose(s,target,atol=1e-11,rtol=1e-11)):hitkeep+=1
                tested+=1
    return tested,hitkeep


def verify_real(p):
    from split_dp import SplitDP
    with np.load(p) as z:d=dict(z)
    old,f,_=legacy(d); b=f['paid_total'];old.target='rot';old.weight=0.;old.dynamic(b)
    got=SplitDP(d).frontier(split=False,weights=(0,1,0,0),max_paid=b)
    target={i:float(s)/((len(d['ids'])-1)*f['rpe_rotation_deg']**2) for i,s in enumerate(old.opt) if np.isfinite(s)}
    assert set(target)==set(got),(target.keys(),got.keys())
    for i,v in target.items():
        np.testing.assert_allclose(field(got[i],'score'),v,rtol=1e-8,atol=1e-9,err_msg=f'{p.name} paid {i}')
    return len(target)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--all-clips',action='store_true');opt=parser.parse_args()
    counts=[verify_short(seed) for seed in (4,7,14)]
    tested,nkeep=map(sum,zip(*counts)); assert nkeep>0,'no minimum requires preserving the prior reference'
    print(f'brute-force: {tested} exact budget objectives agree; at {nkeep} optima every winning route requires native_keep',flush=True)
    files=sorted((ROOT/'outputs/key4_refresh_value/pairs').glob('*.npz'))
    if not opt.all_clips:files=files[:1]
    ncase=sum(verify_real(f) for f in files)
    print(f'legacy: {len(files)} real clip(s), {ncase} feasible exact budgets agree (coupled rotation objective).',flush=True)
