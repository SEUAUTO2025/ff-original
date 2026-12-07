"""Fit causal patch-local correction in complementary channels left out by baseline map."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from cpu_innovation_audit import ARCHIVE,MAPS,ROOT,STAGES
from cpu_common_correction import terms

OUT=ROOT/'outputs/lingbot_spatial_recompute/cpu_local'
FEATURES=('already_read','unread','spatial_shuffle')
RANK=32
RIDGE=.03


def features(dx,kind):
    # Same width and parameter count. Permutation is a spatial negative control.
    if kind=='already_read':return dx[...,::8]
    x=dx[...,1::8]
    return x.roll(7,1) if kind=='spatial_shuffle' else x


def fit_moments(xx,xy):
    chol=torch.linalg.cholesky(xx+RIDGE*xx.diagonal().mean()*torch.eye(xx.shape[0]))
    white=torch.linalg.solve_triangular(chol,xy,upper=False)
    u,s,v=torch.linalg.svd(white,full_matrices=False)
    p=torch.linalg.solve_triangular(chol.T,u[:,:RANK],upper=True)*s[:RANK]
    return p,v[:RANK]


def main():
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True,parents=True)
    labels=json.loads((ARCHIVE/'manifest.json').read_text())['calibration']
    split=json.loads((MAPS/'teacher_audit.json').read_text())
    maps=torch.load(MAPS/'maps.pt',weights_only=True,map_location='cpu')
    train,held=split['training_clips'],split['heldout_clips']
    counts=Counter((labels[i]['dataset'],labels[i]['scene']) for i in train)
    ds=Counter(key[0] for key in counts)
    moments={}; models={}
    for i in train:
        h=torch.load(ARCHIVE/'features'/f'{i:03}.pt',mmap=True,weights_only=True,map_location='cpu')
        dsname,scene=labels[i]['dataset'],labels[i]['scene']
        weight=1/(ds[dsname]*counts[dsname,scene])
        for start,end in STAGES:
            dx,_,err,_=terms(h,start,end,maps[start,end,'patch','temporal'])
            y=err.flatten(0,1)
            for kind in FEATURES:
                x=features(dx,kind).flatten(0,1)
                if (start,kind) not in moments:
                    moments[start,kind]=(torch.zeros(128,128),torch.zeros(128,1024))
                xx,xy=moments[start,kind]
                # Minimize relative error with each scene/source balanced
                xx.addmm_(x.T,x,alpha=weight/len(y));xy.addmm_(x.T,y,alpha=weight/len(y))
    for k, pair in moments.items():models[k]=fit_moments(*pair)
    torch.save(models,OUT/'weights.pt')
    clips=defaultdict(lambda:defaultdict(list))
    for i in held:
        h=torch.load(ARCHIVE/'features'/f'{i:03}.pt',mmap=True,weights_only=True,map_location='cpu')
        dsname,scene=labels[i]['dataset'],labels[i]['scene']
        for start,end in STAGES:
            dx,_,e,_=terms(h,start,end,maps[start,end,'patch','temporal'])
            den=e.square().sum();q=dx.square().mean(-1).topk(4).indices
            movement=dx.square().mean(-1)
            for kind in FEATURES:
                p,v=models[start,kind];x=features(dx,kind)
                for rank in (8,16,32):
                    pred=x@p[:,:rank]@v[:rank]
                    gains=(e.square()-(e-pred).square()).sum(-1)
                    for budget,t in [('all',gains.sum()),('quarter_motion',gains.gather(1,q).sum()),
                                     ('quarter_oracle_gain',gains.topk(4).values.sum()),
                                     ('quarter_random_expected',gains.sum()/4)]:
                        clips[start,kind,rank,budget][dsname,scene].append(float(t/den))
    output=[]
    for (s,k,rank,b),scenes in clips.items():
        split=defaultdict(list)
        for (dsname,_),vals in scenes.items():split[dsname].append(float(np.mean(vals)))
        g=np.random.default_rng(5019)
        draws=np.stack([g.choice(vals,(10000,len(vals)),replace=True).mean(1) for vals in split.values()]).mean(0)
        output.append(dict(start=s,feature=k,rank=rank,selector=b,macro_relative_MSE_removed=np.mean([np.mean(t) for t in split.values()]),nscene_positive=sum(bool(np.mean(t)>0) for t in scenes.values()),ci95=list(np.quantile(draws,[.025,.975])),sources={k:np.mean(v) for k,v in split.items()}))
    (OUT/'summary.json').write_text(json.dumps(dict(frozen_config=dict(rank=RANK,ridge=RIDGE,train_clips=len(train),heldout_clips=len(held),base='original 352-dimensional rank64 temporal update from current-anchor; prediction target residual vector after that estimate; sampled512,16 positions,12 ordinary target frames,stage in isolation'),rows=output),indent=2)+'\n')
    for r in output:
        if r['rank']==32 and (r['selector']=='all' or (r['selector']=='quarter_motion' and r['feature']=='unread')):
            print(r['start'],r['feature'],r['selector'],round(r['macro_relative_MSE_removed']*100,2),r['nscene_positive'],flush=True)

if __name__=='__main__':
    main()
