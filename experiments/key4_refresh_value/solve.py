"""Offline bounded-gap oracle; a ceiling for these snippets, not an online policy."""
import argparse,csv,json,math
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from metrics import rotation_rpe_deg, summarize_pose, teacher_scale

@dataclass(frozen=True)
class Edge:
    anchor:int
    paid:int
    kind:str
    ang2:float
    dep:float

class Replay:
    def __init__(self,d):
        self.ids,self.c,self.r,self.p,self.gt,self.ok,self.m,self.dep=[np.asarray(d[k]) for k in ('ids','commit','regular','native_pose','gt_pose','ok','match_pose','depth_rel')]
        self.r=self.r.astype(bool);self.c=self.c.astype(bool)
        self.n=len(self.ids);self.g=self.ok.shape[1]-1
        assert self.g>=3 and self.n>=3 and np.all(np.diff(self.ids)==1)
        assert np.isfinite(self.p).all() and np.isfinite(self.gt).all()
        self.scale=teacher_scale(self.p,self.gt)
        self.edges=[{} for _ in range(self.n)]
        active=[0]
        for i in range(1,self.n):
            nxt=set()
            for a in active:
                # A commit-only native frame does not change the matching anchor.
                prev=self.p[i-1] if self.c[i-1] or a==i-1 else self.m[i-1,i-1-a]
                assert np.isfinite(prev).all()
                def make(a1,cost,kind,p,dep=0.):
                    e=float(rotation_rpe_deg(prev,p,self.gt[i-1],self.gt[i]))
                    assert np.isfinite(e+dep)
                    nxt.add(a1)
                    return Edge(a1,cost,kind,e*e,float(dep))
                gap=i-a
                if self.c[i]:
                    # Only regular+commit frames refresh for free in actual algorithm.
                    opts=[make(i if self.r[i] else a,0,'commit_refresh' if self.r[i] else 'commit',self.p[i])]
                elif gap<=self.g and self.ok[i,gap]:
                    opts=[make(a,0,'match',self.m[i,gap],self.dep[i,gap]),
                          make(i,1,'refresh',self.p[i])]
                else:
                    # Known failure and proactive refresh lead to IDENTICAL future state.
                    # Canonical action = proactive refresh, preserving lower bound on failed attempts.
                    # For a gap outside the table, only proactive refresh is admissible.
                    opts=[make(i,1,'refresh',self.p[i])]
                self.edges[i][a]=opts
            active=sorted(nxt)
    def fixed(self):
        a=0;p=[self.p[0]];rec=[]
        for i in range(1,self.n):
            opts=self.edges[i][a]
            if self.c[i]: e=opts[0];kind=e.kind
            elif self.r[i]:e=opts[-1];kind='refresh'
            else:
                assert i-a<=self.g, 'fixed baseline outside measured table'
                e=opts[0];kind='fallback' if e.kind=='refresh' else e.kind
            p.append(self.m[i,i-a] if kind=='match' else self.p[i]);rec.append((i,e,kind));a=e.anchor
        return rec,np.array(p)
    def dynamic(self,bmax,seed=42):
        # Suffix DP: minimum sum of squared rotation error for EXACTLY b remaining paid calls.
        # Secondary, depth-budget tradeoff and near-regular schedules use the exact same DAG.
        nxt={a:np.r_[0.,np.full(bmax,np.inf)] for a in {e.anchor for opts in self.edges[-1].values() for e in opts}}
        self.choices={};self.logcount={};self.bmax=bmax
        counts={a:np.r_[0.,np.full(bmax,-np.inf)] for a in nxt}
        for i in range(self.n-1,0,-1):
            new={};cn={}
            for a,opts in self.edges[i].items():
                vals=[];cs=[]
                for e in opts:
                    score=e.ang2 + self.weight*e.dep
                    if self.target=='spacing':
                        score=(i-a-self.spacing)**2 if e.anchor==i else 0.
                    v=np.full(bmax+1,np.inf); c=np.full(bmax+1,-np.inf)
                    v[e.paid:]=score+nxt[e.anchor][:bmax+1-e.paid]
                    c[e.paid:]=counts[e.anchor][:bmax+1-e.paid]
                    vals.append(v);cs.append(c)
                vals=np.asarray(vals);self.choices[i,a]=np.argmin(vals,axis=0)
                new[a]=np.min(vals,axis=0); self.logcount[i,a]=np.array(cs)
                cn[a]=np.logaddexp.reduce(cs)
            nxt,counts=new,cn
        self.opt=nxt[0]
    def route(self,B,rng=None):
        assert np.isfinite(self.opt[B]);a=0;b=B;p=[self.p[0]];rec=[]
        for i in range(1,self.n):
            if rng is None:j=self.choices[i,a][b]
            else:
                v=self.logcount[i,a][:,b];w=np.exp(v-v.max());j=rng.choice(len(w),p=w/w.sum())
            e=self.edges[i][a][j];p.append(self.m[i,i-a] if e.kind=='match' else self.p[i]);rec.append((i,e,e.kind));a=e.anchor;b-=e.paid
        assert b==0
        return rec,np.array(p)
    def report(self,res):
        rec,p=res
        s=summarize_pose(p,self.gt,self.scale,native_poses=self.p)
        # Include common initial frame (native) in quality and total native call count.
        s.update(depth_teacher_absrel_pct=100*sum(e.dep for _,e,_ in rec)/len(p),
               paid_total=sum(e.paid for _,e,_ in rec), paid_scheduled=sum(k=='refresh' for _,_,k in rec),
               fallback=sum(k=='fallback' for _,_,k in rec), matched=sum(k=='match' for _,_,k in rec),
               commit_writes=int(self.c[1:].sum()), native_total=len(p)-sum(k=='match' for _,_,k in rec),
               paid_frame_ids=[int(self.ids[i]) for i,e,_ in rec if e.paid])
        assert np.isclose(s['rpe_rotation_deg']**2,np.mean([e.ang2 for _,e,_ in rec]),rtol=3e-4,atol=1e-7)
        return s

def solve(f,nrand,seed):
    with np.load(f,allow_pickle=False) as d:r=Replay(d)
    fixed=r.report(r.fixed()); b=fixed['paid_total'];rng=np.random.default_rng(seed)
    r.weight=0.;r.target='rot';r.dynamic(b)
    rows=[dict(policy='fixed_key4',**fixed),
          dict(policy='native',**summarize_pose(r.p,r.gt,r.scale,native_poses=r.p),
               depth_teacher_absrel_pct=0.,native_total=r.n,paid_total=int((~r.c[1:]).sum()))]
    budgets=sorted(set([b,max(0,b-1),int(.8*b),int(.6*b),int(.5*b)]),reverse=True)
    infeasible=[];random_q={}
    for B in budgets:
        if not np.isfinite(r.opt[B]):infeasible.append(B);continue
        rows.append(dict(policy='gt_rotation_oracle',**r.report(r.route(B))))
        rr=[r.report(r.route(B,rng)) for _ in range(nrand)]
        random_q[B]={k:list(map(float,np.percentile([z[k] for z in rr],[10,50,90]))) for k in ['rpe_rotation_deg','depth_teacher_absrel_pct','ate_common_m','rpe_translation_m']}
    # Smooth, deterministic schedule, using only timing/commits and enumerated fallback feasibility.
    for B in budgets:
        if B in infeasible:continue
        r.target='spacing';r.spacing=r.n/max(1,B+np.sum(r.c[1:]&r.r[1:]));r.dynamic(b)
        rows.append(dict(policy='near_uniform_budget',**r.report(r.route(B))))
    # Rotation-depth tradeoff (oracle uses GT and full native-depth counterfactuals).
    # Grid normalized to the measured fixed baselines so all clips use the same weights.
    for ratio in (.1,1.,10.,100.):
        r.target='rot';r.weight=ratio*fixed['rpe_rotation_deg']**2/max(1e-6,fixed['depth_teacher_absrel_pct']/100);r.dynamic(b)
        for B in budgets:
            if B not in infeasible:rows.append(dict(policy='joint_oracle_'+str(ratio),**r.report(r.route(B))))
    result=dict(source=f.name,clip_ids=[int(r.ids[0]),int(r.ids[-1])],max_match_gap=r.g,
                n_frames=r.n,random_n=nrand,random_seed=seed,random_p10_p50_p90=random_q,
                infeasible_paid_budgets=infeasible,rows=rows,
                notes='Only same immutable native cache, commit-only updates held fixed; shared native start outside paid budget. Paid calls include fallback. Oracle is retrospective exact over bounded-gap candidate actions, with ground truth and realized outcomes; random controls uniform over feasible replay paths at exact paid budget (retrospective feasibility). Nonbaseline proactive refresh and failed match produce identical outputs; canonical choice proactive, so failure count is a lower bound not an online prediction. Sim3 metrics on individual short clips. Depth scored relative to original model, not GT. Counts do not imply FPS.')
    out=f.with_suffix('.solve.json');tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,allow_nan=False,default=lambda x:x.item()));tmp.replace(out)
    cols=['policy','paid_total','native_total','ate_common_m','rpe_translation_m','rpe_rotation_deg','depth_teacher_absrel_pct','fallback']
    with f.with_suffix('.solve.csv').open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(rows)
    print(f, 'baseline',b, 'rot',round(fixed['rpe_rotation_deg'],4),'oracle',[(x['paid_total'],round(x['rpe_rotation_deg'],4)) for x in rows if x['policy']=='gt_rotation_oracle'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tables',nargs='+',type=Path);p.add_argument('--random',type=int,default=32);p.add_argument('--seed',type=int,default=7821)
    a=p.parse_args()
    for f in a.tables:solve(f,a.random,a.seed)
