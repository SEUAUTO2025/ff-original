"""Evaluate teacher stage prediction from committed frames only, on the actual next frame."""
from pathlib import Path
import json
import time
import numpy as np
import torch
from torch.nn.functional import normalize

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'outputs/lingbot2_training_free'
OUT=ROOT/'outputs/lingbot2_state_transfer_audit'
ANCHORS=[8,12,16,20,24,28]


def predictions(prev_x,prev_d,x,d,q):
    yield 'identity',torch.zeros_like(d)
    yield 'static',d
    dp=d[:,5:]
    xp=x[:,5:]
    qp=q[:,5:]
    key=normalize(xp[:,:,::4],dim=-1)
    query=normalize(qp[:,:,::4],dim=-1)
    w=torch.softmax((query@key.transpose(-1,-2))*32.,dim=-1)
    near=w@dp
    yield 'content',torch.cat((d[:,:5],near),dim=1)
    xc=xp-xp.mean(dim=1,keepdim=True)
    dc=dp-dp.mean(dim=1,keepdim=True)
    var=xc.square().mean(dim=1,keepdim=True)
    # Shrink channels with weak cross-patch excitation toward identity for y=x+delta.
    diag=(xc*dc).mean(dim=1,keepdim=True)/(var+.01*var.mean(dim=-1,keepdim=True)+1.e-12)
    diff=q-x
    yield 'diagonal',d+diff*diag
    gram=xc@xc.transpose(-1,-2)
    ev,U=torch.linalg.eigh(gram)
    for rank in [4,8,15]:
        basis=U[:,:,-rank:]
        reg=ev.sum(dim=1,keepdim=True)*.001/15
        left=xc.transpose(-1,-2)@basis
        right=(basis.transpose(-1,-2)@dc)/(ev[:,-rank:]+reg).clamp_min(1e-8)[:,:,None]
        pred=d+(diff@left)@right
        yield f'rank{rank}',pred
        if rank==8:
            # Fit low-rank after per-channel effect in the same anchor.
            dr=dc-xc*diag
            right=(basis.transpose(-1,-2)@dr)/(ev[:,-rank:]+reg).clamp_min(1e-8)[:,:,None]
            yield 'diagonal_rank8',d+diff*diag+(diff@left)@right
            yield 'content_rank8',torch.cat((pred[:,:5],near+((qp-w@xp)@left)@((basis.transpose(-1,-2)@dc)/(ev[:,-rank:]+reg).clamp_min(1e-8)[:,:,None])),dim=1)
    # Rank-one derivative per token across the previous two committed frames.
    v=x-prev_x
    alpha=(diff*v).sum(-1,keepdim=True)/v.square().sum(-1,keepdim=True).clamp_min(1.e-12)
    yield 'temporal_rank1',d+alpha.clamp(-1,1)*(d-prev_d)


def main():
    torch.set_num_threads(2)
    records=json.loads((SOURCE/'manifest.json').read_text())
    holdout=set(map(tuple,records['ridge_holdout_scenes']))
    rows=[]
    for clip,m in enumerate(records['calibration']):
        states=torch.load(SOURCE/'features'/f'{clip:03}.pt',mmap=True,weights_only=True,map_location='cpu')
        assert states.shape==(25,30,21,1024)
        for a,b in [(6,9),(7,8),(12,15)]:
            x=states[a,ANCHORS]
            y=states[b+1,ANCHORS]
            xprev=states[a,[t-1 for t in ANCHORS]]
            yprev=states[b+1,[t-1 for t in ANCHORS]]
            q=states[a,[t+1 for t in ANCHORS]]
            truth=states[b+1,[t+1 for t in ANCHORS]]-q
            for name,pred in predictions(xprev,yprev-xprev,x,y-x,q):
                residual=(pred-truth).square().sum(dim=-1)
                teacher=truth.square().sum(dim=-1)
                groups={'cam':slice(0,1),'register':slice(1,5),'patch':slice(5,None)}
                row=dict(clip=clip,ds=m['dataset'],scene=m['scene'],test=(m['dataset'],m['scene']) in holdout,
                         interval=f'{a}-{b}',method=name)
                for key,region in groups.items():
                    row[key]=float(residual[:,region].sum()/teacher[:,region].sum().clamp_min(1e-12))
                rows.append(row)
        if clip%25==0:print('done',clip,flush=True)
    (OUT/'clip_errors.json').write_text(json.dumps(rows,allow_nan=False))
    from collections import defaultdict
    by_scene=defaultdict(list)
    keys=('cam','register','patch')
    for r in rows:
        by_scene[(r['test'],r['interval'],r['method'],r['ds'],r['scene'])].append([r[k] for k in keys])
    by_ds=defaultdict(list)
    for group,vals in by_scene.items():
        by_ds[group[:-1]].append(np.mean(vals,axis=0))
    total=defaultdict(list)
    for group,vals in by_ds.items():
        total[group[:-1]].append(np.mean(vals,axis=0))
    summary=[]
    for (test,interval,method),vals in total.items():
        summary.append(dict(test=test,interval=interval,method=method,**dict(zip(keys,np.mean(vals,axis=0).tolist()))))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('saved',len(rows),flush=True)


if __name__=='__main__':
    main()
