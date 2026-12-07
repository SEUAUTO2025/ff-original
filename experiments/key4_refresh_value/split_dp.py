"""Retrospective paid-action oracle on fixed pair archives. See SplitDP.frontier."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from metrics import _alignment,_rotation

def _rmask(x): return np.swapaxes(x,-2,-1)
class SplitDP:
    """Exact budget DP, including predecessor output identity in the state for RPE.

    State after frame i = (anchor age clipped beyond G, did previous pose come
    from the matching path?). The previous matched pose is uniquely determined
    by frame index and this age. The native output need not become an anchor.
    """
    def __init__(self,d):
        self.ids=np.asarray(d['ids']); self.n=len(self.ids)
        self.c=np.asarray(d['commit'],bool);self.r=np.asarray(d['regular'],bool)
        self.p=np.asarray(d['native_pose'],float);self.gt=np.asarray(d['gt_pose'],float)
        self.m=np.asarray(d['match_pose'],float);self.z=np.asarray(d['depth_rel'],float)
        self.ok=np.asarray(d['ok'],bool);self.g=self.ok.shape[1]-1
        assert self.g>=1 and self.n>=3
        # Each candidate pose is orthogonalized once. Unavailable table cells
        # get harmless placeholders, but legality always depends on self.ok.
        self.m=np.where(self.ok[:,:,None,None],self.m,self.p[:,None,:,:])
        self.m[:,0]=self.p
        self.ro=_rotation(self.m); rg=_rotation(self.gt)
        s,U,t=_alignment(self.p,self.gt)
        self.gr=_rmask(rg[:-1])@rg[1:]
        self.gd=np.einsum('nji,nj->ni',rg[:-1],np.diff(self.gt[:,:3,3],axis=0))
        self.scale=s
        self.pos=np.sum((s*self.m[:,:,:3,3]@U.T+t-self.gt[:,None,:3,3])**2,axis=-1)
        self.initial=np.array([self.pos[0,0],0.,0.,0.])
        self.edges={v:self._graph(v) for v in (False,True)}
        self.fixed=self._fixed()
        self.den=np.maximum(np.array([self.fixed['ate_common_m']**2,self.fixed['rpe_rotation_deg']**2,
                    self.fixed['rpe_translation_m']**2,self.fixed['depth_teacher_absrel_pct']/100]),1e-12)
        self.counts=np.array([self.n,self.n-1,self.n-1,self.n])

    def _cost(self,i,old,cur):
        old,cur=np.asarray(old),np.asarray(cur)
        o=self.ro[i-1,old];h=self.ro[i,cur]
        rot=_rmask(self.gr[i-1])@_rmask(o)@h
        skew=np.stack([rot[...,2,1]-rot[...,1,2],rot[...,0,2]-rot[...,2,0],rot[...,1,0]-rot[...,0,1]],axis=-1)
        ang=np.rad2deg(np.arctan2(np.linalg.norm(skew,axis=-1),np.trace(rot,axis1=-2,axis2=-1)-1))
        tr=self.m[i,cur,:3,3]-self.m[i-1,old,:3,3]
        v=self.scale*np.einsum('...ji,...j->...i',o,tr)-self.gd[i-1]
        assert np.isfinite(self.z[i,cur]).all()
        return np.stack([self.pos[i,cur],ang**2,np.sum(v**2,axis=-1),np.where(cur==0,0.,self.z[i,cur])],axis=-1)

    def _graph(self,split):
        # Each edge table row has [match or forced commit, native/new reference,
        # native/keep old reference], with invalid choices masked independently.
        prev=[(0,False)];edges=[]
        for i in range(1,self.n):
            E=[]
            for j,(last,matched) in enumerate(prev):
                age=last+1; nextage=min(age,self.g+1); o=last if matched else 0
                def add(k,newstate,cur,paid,tag): E.append((j,k,newstate,o,cur,paid,tag))
                if self.c[i]:
                    add(0,(0 if self.r[i] else nextage,False),0,0,'commit_refresh' if self.r[i] else 'commit')
                else:
                    if age<=self.g and self.ok[i,age]: add(0,(age,True),age,0,'match')
                    add(1,(0,False),0,1,'refresh')
                    if split and age<=self.g: add(2,(nextage,False),0,1,'native_keep')
            after=sorted({e[2] for e in E});index={s:j for j,s in enumerate(after)}
            j,k,_,o,u,q,tag=zip(*E);j=np.asarray(j);k=np.asarray(k)
            shape=(len(prev),3)
            nxt=np.full(shape,-1,int);paid=np.zeros(shape,int);kind=np.full(shape,'',dtype='<U15')
            feat=np.zeros((*shape,4),float);nxt[j,k]=[index[e[2]] for e in E];paid[j,k]=q;kind[j,k]=tag
            feat[j,k]=self._cost(i,o,u)
            edges.append((nxt,paid,kind,feat,len(after)))
            prev=after
        return edges

    def _report(self,acts,terms):
        a=np.asarray(terms,float)
        actions=['initial']+list(acts)
        return dict(ate_common_m=float(np.sqrt(a[0]/self.n)),rpe_rotation_deg=float(np.sqrt(a[1]/(self.n-1))),
            rpe_translation_m=float(np.sqrt(a[2]/(self.n-1))),depth_teacher_absrel_pct=float(100*a[3]/self.n),
            n_keep=acts.count('native_keep'),paid_total=sum(k in ('native_keep','refresh','fallback') for k in acts),
            native_total=self.n-acts.count('match'),actions=actions)
    def _fixed(self):
        ed=self.edges[False];a=self.initial.copy();s=0;acts=[];ref=0
        for i,(nxt,paid,kind,z,nn) in enumerate(ed,1):
            j=int(not self.c[i] and (self.r[i] or nxt[s,0]<0));tag=kind[s,j]
            if tag=='refresh' and not self.r[i]:
                assert i-ref<=self.g
                tag='fallback'
            a+=z[s,j];acts.append(str(tag));s=nxt[s,j];assert s>=0
            if tag in ('refresh','commit_refresh','fallback'):ref=i
        return self._report(acts,a)

    def frontier(self,split,weights=(1,1,1,1),max_paid=None):
        """Return optimal rows for each *exact* paid budget up to max_paid (default: fixed Key4).
        Weights order: common-ATE², rotation-RPE², translation-RPE², depth-AbsRel.
        Ties prefer existing match/refresh over the newly allowed keep action.
        """
        ed=self.edges[bool(split)];B=self.fixed['paid_total'] if max_paid is None else int(max_paid)
        w=np.array(weights,float);assert w.shape==(4,) and np.all(w>=0) and w.sum()>0
        w=w/w.sum()/self.den/self.counts
        ans=np.full((ed[-1][-1],B+1),np.inf);ans[:,0]=0.;routes=[]
        for nxt,paid,kind,z,nn in ed[::-1]:
            q=np.full((*nxt.shape,B+1),np.inf);delta=z@w
            for k,cost in enumerate((0,1,1)):
                good=nxt[:,k]>=0
                if good.any():
                    assert np.all(paid[good,k]==cost)
                    q[good,k,cost:]=ans[nxt[good,k],:B+1-cost]+delta[good,k,None]
            routes.append(np.argmin(q,axis=1));ans=q.min(axis=1)
        ans=ans[0]+self.initial@w;routes.reverse();results={}
        for b in range(B+1):
            if not np.isfinite(ans[b]):continue
            left=b;s=0;tot=self.initial.copy();act=[]
            for table,(nxt,paid,kind,z,nn) in zip(routes,ed):
                k=table[s,left];act.append(str(kind[s,k]));tot+=z[s,k];left-=paid[s,k];s=nxt[s,k]
                assert s>=0
            assert left==0 and np.isclose(tot@w,ans[b],rtol=1e-9,atol=1e-10)
            row=self._report(act,tot);row['score']=float(ans[b]); assert row['paid_total']==b
            results[b]=row
        return results

DEFAULT_WEIGHTS={'balanced':[1,1,1,1],'ate':[1,0,0,0],'rotation':[0,1,0,0],
 'translation':[0,0,1,0],'depth':[0,0,0,1],'ate_priority':[4,1,1,1],
 'pose':[1,1,1,0],'rotation_depth':[0,1,0,1],'depth_priority':[1,1,1,4]}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tables',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);rows=[]
    for f in a.tables:
        with np.load(f) as z:d=SplitDP(z)
        for name,w in DEFAULT_WEIGHTS.items():
            c=d.frontier(False,w);s=d.frontier(True,w)
            assert all(s[b]['score']<=x['score']+1e-10 for b,x in c.items())
            for mode,v in [('coupled',c),('split',s)]:
                for b,x in v.items():rows.append(dict(clip=f.stem,fixed_paid=d.fixed['paid_total'],mode=mode,objective=name,**x))
        print(f.stem,'ok',flush=True)
    (a.out/'routes.json').write_text(json.dumps(rows,allow_nan=False))
    with (a.out/'frontier.csv').open('w') as g:
        wr=csv.DictWriter(g,[k for k in rows[0] if k!='actions'],extrasaction='ignore');wr.writeheader();wr.writerows(rows)
