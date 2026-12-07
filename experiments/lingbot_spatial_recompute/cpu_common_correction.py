"""Test whether sparse exact endpoints or cheap scene summaries can correct *other* patches."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from cpu_innovation_audit import ARCHIVE, MAPS, ROOT, STAGES, ANCHOR, TARGET, design

OUT=ROOT/'outputs/lingbot_spatial_recompute/cpu_common'
EPS=1.e-9
WIDTH=32
FAMILIES=('local_mean','stats','past','full')
RIDGE=.05


def terms(h,start,end,mapping):
    x,a,b=[h[start,t].float() for t in (TARGET,ANCHOR,ANCHOR-4)]
    xt,at,bt=[h[end+1,t].float() for t in (TARGET,ANCHOR,ANCHOR-4)]
    left,right=mapping
    err=(xt-x-at+a)[:,5:] - design(x-a)@left@right
    prev=(at-a-bt+b)[:,5:] - design(a-b)@left@right
    dx=(x-a)[:,5:]
    specials=(x-a)[:,:5]
    return dx, specials, err, prev


def summarize(dx, specials, previous, used):
    d=dx[:,used,::16]
    p=previous[:,used,::16]
    mu=d.mean(1);sd=d.std(1,unbiased=False)
    local_mean=dx[:,used,::4].mean(1)
    stats=torch.cat((mu,sd,specials[:,0,::16],specials[:,1:,::16].mean(1)),-1)
    past=p.mean(1)
    # All learned arms receive 256 scalar inputs (plus ridge-regularized bias).
    full=torch.cat((mu,sd,past,specials[:,0,::16]),-1)
    past_only=previous[:,used,::4].mean(1)
    return dict(local_mean=local_mean,stats=stats,past=past_only,full=full)


def fit(rows):
    xs=torch.cat([r[0] for r in rows]); ys=torch.cat([r[1] for r in rows])
    wt=torch.cat([torch.full((len(r[0]),1),r[2]) for r in rows])
    w=wt/wt.sum(); xmu=(xs*w).sum(0); xstd=((xs-xmu).square()*w).sum(0).sqrt().clamp_min(1.e-4)
    a=(xs-xmu)/xstd; ymu=(ys*w).sum(0)
    xx=a.T@(a*w);xy=a.T@((ys-ymu)*w)
    lin=torch.linalg.solve(xx+RIDGE*torch.eye(len(xx)),xy)
    return xmu,xstd,ymu,lin


def predict(features, model):
    m,s,y,w=model
    return (features-m)/s @ w + y


def accumulate(store,key,error,est):
    # All errors and residual predictions in fp32. Compare each clip separately.
    total=error.square().sum().item()
    removed=total-(error-est).square().sum().item()
    val=store.setdefault(key,[0.,0.]);val[0]+=removed;val[1]+=total


def main():
    torch.set_num_threads(2);OUT.mkdir(parents=True,exist_ok=True)
    archive=json.loads((ARCHIVE/'manifest.json').read_text())['calibration']
    audit=json.loads((MAPS/'teacher_audit.json').read_text())
    train,held=audit['training_clips'],audit['heldout_clips']
    c=Counter((archive[i]['dataset'],archive[i]['scene']) for i in train)
    ds=Counter(k[0] for k in c)
    models=torch.load(MAPS/'maps.pt',weights_only=True,map_location='cpu')
    fits={};sums=defaultdict(list)
    # Fixed spatial interleave, 8/8 held-out patch observations per direction.
    selectors={'all':torch.arange(16),'even':torch.arange(0,16,2),'odd':torch.arange(1,16,2)}
    for i in train:
        h=torch.load(ARCHIVE/'features'/f'{i:03}.pt',weights_only=True,map_location='cpu',mmap=True)
        wt=1/(ds[archive[i]['dataset']]*c[archive[i]['dataset'],archive[i]['scene']])
        for start,end in STAGES:
            dx,sp,err,pr=terms(h,start,end,models[start,end,'patch','temporal'])
            # Train only the standard full-16 arm. Cross-split tests reuse these *same* weights.
            ft=summarize(dx,sp,pr,selectors['all'])
            for kind in FAMILIES:
                sums[start,kind].append((ft[kind],err.mean(1),wt))
    for k,v in sums.items():fits[k]=fit(v)
    torch.save(fits, OUT/'weights.pt')
    store={}; per_source=defaultdict(lambda:defaultdict(list))
    for i in held:
        h=torch.load(ARCHIVE/'features'/f'{i:03}.pt',weights_only=True,map_location='cpu',mmap=True)
        for start,end in STAGES:
            dx,sp,e,pr=terms(h,start,end,models[start,end,'patch','temporal'])
            for inp,ev in [('all','all'),('even','odd'),('odd','even')]:
                se=selectors[ev]; si=selectors[inp]; target=e[:,se]
                scope='same_16' if inp=='all' else 'disjoint_8'
                fs=summarize(dx,sp,pr,si)
                cand={k:predict(fs[k], fits[start,k])[:,None] for k in FAMILIES}
                cand['true_group_mean']=e[:,si].mean(1,keepdim=True)
                cand['previous_true_error_mean']=pr[:,si].mean(1,keepdim=True)
                cand['full_shuffled_frame']=cand['full'].roll(6,0)
                cand['full_wrong_sign']=-cand['full']
                for k,p in cand.items():
                    accumulate(store,(start,scope,i,k,'patch_MSE'),target,p)
                    accumulate(store,(start,scope,i,k,'mean_MSE'),target.mean(1,keepdim=True),p)
            # Four accurate endpoint vectors at selected sites emulate paid sparse updates.
            # Construct an independent random set per frame plus a deterministic motion set.
            g=torch.Generator().manual_seed(41099+start+i)
            for by,idx in [('random',torch.rand(len(e),16,generator=g).topk(4).indices),
                           ('motion',dx.square().sum(-1).topk(4).indices),
                           ('grid',torch.stack([torch.arange(j%4,16,4) for j in range(len(e))]))]:
                touched=torch.zeros((len(e),16),dtype=torch.bool).scatter_(1,idx,True)
                cmean=e[touched].reshape(len(e),4,-1).mean(1,keepdim=True)
                rest=e[~touched].reshape(len(e),12,-1)
                for label,f in [('paid_mean',cmean),('paid_half_mean',.5*cmean),
                                ('paid_shuffled',cmean.roll(6,0)),('paid_wrong',-cmean)]:
                    accumulate(store,(start,'leave_12',i,by+'_'+label,'patch_MSE'),rest,f)
    for (s,scope,i,k,target),v in store.items():
        name=archive[i]['dataset'],archive[i]['scene']
        per_source[s,scope,k,target][name].append(v[0]/max(v[1],EPS))
    result=[]
    for (s,scope,k,target),scene in per_source.items():
        src=defaultdict(list)
        for (source,_),clips in scene.items():src[source].append(float(np.mean(clips)))
        rng=np.random.default_rng(5257)
        draws=np.stack([rng.choice(scores,(10000,len(scores)),replace=True).mean(1) for scores in src.values()]).mean(0)
        result.append(dict(start=s,scope=scope,method=k,target=target,relative_squared_error_removed=np.mean([np.mean(v) for v in src.values()]),source_means={source:np.mean(v) for source,v in src.items()},positive_scenes=sum(bool(np.mean(v)>0) for v in scene.values()),ci95=list(np.quantile(draws,[.025,.975]))))
    out=dict(train_clips=len(train),heldout_clips=len(held),ridge=RIDGE,summary=result,
             sampling='Native 512x288 archived full teacher, 16 linspace positions among 576; 12 ordinary frames per clip, lags 1/2/3 and 4 complete previous key states, stage in isolation. No training or test GT. Actual sparse partial recomputation can diverge from precise oracle endpoint error.',
             grouping='clip pooled squared error ratio, scene mean, source mean, equal mean across three sources. Observation/target halves use disjoint interleaved patch IDs and the same full-grid fitted model. Frozen base temporal map uses the original 16-patch shared term in all arms.')
    (OUT/'result.json').write_text(json.dumps(out,indent=2)+'\n')
    for r in result:
        if r['target']=='patch_MSE' and r['method'] in ('local_mean','stats','full','full_shuffled_frame','true_group_mean','grid_paid_half_mean','grid_paid_shuffled','motion_paid_half_mean'):
            print(r['start'],r['scope'],r['method'], round(r['relative_squared_error_removed']*100,3),r['positive_scenes'])


if __name__=='__main__':
    main()
