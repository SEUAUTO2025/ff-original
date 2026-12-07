"""Fit temporal stage innovations without labels on archived block activations."""
import json
from pathlib import Path
import collections
import torch

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'outputs/lingbot2_training_free'
OUT=ROOT/'outputs/lingbot2_differential'
GAPS=[(5,10),(12,16),(18,22),(6,9),(7,8)]
ROLES={'cam':slice(0,1),'reg':slice(1,5),'patch':slice(5,None)}
ANCHOR=torch.arange(8,26,4).repeat_interleave(3)
TARGET=ANCHOR+torch.tensor([1,2,3]).repeat(5)
RANK=64

def design(x, x0, role, mode):
    # Shared camera, registers and spatial mean carry whole-frame dynamics.
    local=x if mode=='absolute' else x-x0
    shared=torch.cat((local[...,0,::32],local[...,1:5,::32].mean(-2),local[...,5:,::32].mean(-2)),dim=-1)
    selected=local[...,ROLES[role],::4]
    return torch.cat((selected,shared.unsqueeze(-2).expand(*selected.shape[:-1],shared.shape[-1])),dim=-1)

def lowrank(rxx,rxy):
    scale=rxx.diagonal().mean().clamp_min(1.e-8)
    l=torch.linalg.cholesky(rxx+torch.eye(len(rxx),dtype=rxx.dtype)*scale*.03)
    whiten=torch.linalg.solve_triangular(l,rxy,upper=False)
    u,s,v=torch.linalg.svd(whiten,full_matrices=False)
    return ((torch.linalg.solve_triangular(l.T,u[:,:RANK],upper=True)*s[:RANK]).float(),v[:RANK].float())

def read_state(index):
    return torch.load(SOURCE/'features'/f'{index:03}.pt',weights_only=True,mmap=True,map_location='cpu')

def dataset_balancing(records,indices):
    counts=collections.Counter((records[i]['dataset'],records[i]['scene']) for i in indices)
    scene_counts=collections.Counter(k[0] for k in counts)
    return {i:1/(counts[(records[i]['dataset'],records[i]['scene'])]*scene_counts[records[i]['dataset']]) for i in indices}

def train(records,train_ids):
    sums={}
    clip_w=dataset_balancing(records,train_ids)
    for i in train_ids:
        h=read_state(i)
        for start,end in GAPS:
            x=h[start,TARGET];x0=h[start,ANCHOR];d=h[end+1,TARGET]-x;d0=h[end+1,ANCHOR]-x0
            for role,sl in ROLES.items():
                for mode in ('absolute','temporal'):
                    feats=design(x,x0,role,mode).reshape(-1,352).double()
                    z=(d if mode=='absolute' else d-d0)[:,sl].reshape(-1,1024).double()
                    weight=clip_w[i]/len(feats)
                    key=(start,end,role,mode)
                    if key not in sums:sums[key]=[torch.zeros(352,352,dtype=torch.double),torch.zeros(352,1024,dtype=torch.double)]
                    sums[key][0].addmm_(feats.T,feats,alpha=weight)
                    sums[key][1].addmm_(feats.T,z,alpha=weight)
    return {key:lowrank(*v) for key,v in sums.items()}

def evaluate(records,ids,maps):
    by=collections.defaultdict(list)
    for i in ids:
        h=read_state(i)
        for start,end in GAPS:
            x=h[start,TARGET];x0=h[start,ANCHOR];d=h[end+1,TARGET]-x;d0=h[end+1,ANCHOR]-x0
            off=ANCHOR.roll(6)
            oldx=h[start,off];oldd=h[end+1,off]-oldx
            for role,sl in ROLES.items():
                z=d[:,sl];cached=d0[:,sl]
                predictions={'hold':cached,'stale':oldd[:,sl],'identity':torch.zeros_like(z)}
                for mode in ('absolute','temporal','temporal_wrong_time'):
                    mapmode='temporal' if mode.startswith('temporal') else 'absolute'
                    wrong=mode=='temporal_wrong_time'
                    f=design(x,oldx if wrong else x0,role,mapmode)
                    left,right=maps[start,end,role,mapmode]
                    y=(f@left)@right
                    predictions[mode]=y if mode=='absolute' else y+(oldd[:,sl] if wrong else cached)
                denomin=z.square().sum().clamp_min(1.e-10)
                for name,y in predictions.items():
                    by[(i,start,end,role,name)]=float((y-z).square().sum()/denomin)
    weights=dataset_balancing(records,ids)
    ds_count=len(set(records[i]['dataset'] for i in ids))
    rows=[]
    for start,end in GAPS:
        for role in ROLES:
            rows.append({'gap':[start,end],'role':role,**{m:sum(by[i,start,end,role,m]*weights[i] for i in ids)/ds_count for m in ['hold','stale','identity','absolute','temporal','temporal_wrong_time']}})
    return rows

def main():
    torch.set_num_threads(3)
    info=json.loads((SOURCE/'manifest.json').read_text())
    records=info['calibration']
    hold=set(map(tuple,info['ridge_holdout_scenes']))
    trainids=[i for i,q in enumerate(records) if (q['dataset'],q['scene']) not in hold]
    testids=[i for i in range(len(records)) if i not in trainids]
    print('training',len(trainids),len(testids),flush=True)
    maps=train(records,trainids)
    torch.save(maps,OUT/'maps.pt')
    result=evaluate(records,testids,maps)
    (OUT/'teacher_audit.json').write_text(json.dumps(dict(training_clips=trainids,heldout_clips=testids,rank=RANK,
        observations='Entire 30-frame full stream commits every frame, anchors are synthetic at 8,12,16,20,24, target lags 1/2/3; only 16 spatial samples, no task metrics. Per-scene/dataset equal weight.',errors=result),indent=2))
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
