"""Test whether measured patch residual vectors can be transported to unseen patches by entry-state similarity."""
from collections import defaultdict
import json

import numpy as np
import torch

from cpu_common_correction import terms
from cpu_innovation_audit import ARCHIVE, MAPS, ROOT, STAGES, TARGET


def interpolate(x, y, sample, center=False):
    # A single untuned ridge as a fraction of the observed Gram diagonal.
    # Each frame fits using its four measured patches. All other target residuals stay hidden.
    obs = x[:,sample]
    if center:
        offset = obs.mean(1,keepdim=True)
        obs, x = obs-offset, x-offset
        c = y.mean(1,keepdim=True)
        y = y-c
    else:
        c = 0
    gram = obs@obs.transpose(1,2)
    reg = gram.diagonal(dim1=1,dim2=2).mean(1).clamp_min(1.e-6)*.25
    coeff = torch.linalg.solve(gram + reg[:,None,None]*torch.eye(len(sample)),
                               (x@obs.transpose(1,2)).transpose(1,2)).transpose(1,2)
    return coeff@y+c


def main():
    torch.set_num_threads(2)
    folds = torch.randperm(16,generator=torch.Generator().manual_seed(2026)).view(4,4)
    split=json.loads((MAPS/'teacher_audit.json').read_text())
    labels=json.loads((ARCHIVE/'manifest.json').read_text())['calibration']
    weights=torch.load(MAPS/'maps.pt',weights_only=True,map_location='cpu')
    scene_rows=defaultdict(list)
    for clip in split['heldout_clips']:
        h=torch.load(ARCHIVE/'features'/f'{clip:03}.pt',mmap=True,weights_only=True,map_location='cpu')
        label=labels[clip]; key=label['dataset'],label['scene']
        for start,end in STAGES:
            dx,_,err,prev=terms(h,start,end,weights[start,end,'patch','temporal'])
            features={'change':dx[...,::16], 'state':h[start,TARGET,5:,::16].float(),
                      'last_error':prev[...,::16]}
            sums=defaultdict(float); dots=defaultdict(float); energies=defaultdict(float); den=0.
            for sample in folds:
                unseen=torch.ones(16,dtype=torch.bool);unseen[sample]=False
                y=err[:,sample]
                estimates={'mean':y.mean(1,keepdim=True).expand_as(err)}
                for tag,f in features.items():
                    estimates[tag]=interpolate(f,y,sample)
                    if tag=='change':
                        estimates[tag+'_centered']=interpolate(f,y,sample,center=True)
                        estimates[tag+'_shuffled']=interpolate(f,y.roll(1,1),sample)
                target=err[:,unseen]
                den+=float(target.square().sum())
                for method,v in estimates.items():
                    pred=v[:,unseen]
                    sums[method]+=float((target-pred).square().sum())
                    dots[method]+=float((target*pred).sum())
                    energies[method]+=float(pred.square().sum())
            for method,v in sums.items():
                scene_rows[start,method,key].append(1-v/den)
                opt=max(0.,dots[method])/max(energies[method],1e-12)
                scene_rows[start,method+'_oracle_scalar',key].append(opt*max(0.,dots[method])/den)
    agg=defaultdict(dict)
    for (start,method,(dataset,scene)),g in scene_rows.items():
        agg[start,method].setdefault(dataset,[]).append(np.mean(g))
    rows=[]
    for (stage,name),groups in sorted(agg.items()):
        macro={k:float(np.mean(v)) for k,v in groups.items()}
        rows.append(dict(stage=stage,method=name,source_balanced_MSE_removed=float(np.mean(list(macro.values()))),per_source=macro,
                         positive_scenes=sum(sum(np.asarray(v)>0) for v in groups.values()).item()))
    dest=ROOT/'outputs/lingbot_spatial_recompute/cpu_kernel.json'
    dest.write_text(json.dumps(dict(scope='Heldout native stage features sampled at 16 positions, each of 4 disjoint fixed budgets observes four positions and predicts the other twelve. 12 causal target frames per clip. Teacher observed residuals; no full-model predictions or speed.',heldout=len(split['heldout_clips']),rows=rows),indent=2)+'\n')
    for r in rows:
        print(r['stage'],r['method'],round(100*r['source_balanced_MSE_removed'],2),r['positive_scenes'])


if __name__=='__main__':
    main()
