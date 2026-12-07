"""Fit equal-capacity second-stage repairs with either conditional or native-rollout supervision."""
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
CAL = ROOT/'outputs/lingbot_spatial_recompute/closed_loop_calibration'
OUT = ROOT/'outputs/lingbot_spatial_recompute/rollout'
LABELS = ('conditional','rollout','inherited')
ROLES = dict(cam=slice(0,1), reg=slice(1,5), patch=slice(5,None))

def dataset(clip):
    path = Path(clip['path'])
    if not path.is_absolute():
        path = CAL/path
    with np.load(path) as d:
        delta = torch.from_numpy(d['x_student'][...,::4].astype(np.float32)) - torch.from_numpy(d['x_anchor'][...,::4].astype(np.float32))
        shared = torch.from_numpy(d['shared_delta'].astype(np.float32))
        x = torch.cat((delta,shared[:,None].expand(-1,delta.shape[1],-1)),-1)
        approx = torch.from_numpy(d['y_approx'].astype(np.float32))
        cond = torch.from_numpy(d['y_cond'].astype(np.float32))
        native = torch.from_numpy(d['y_native'].astype(np.float32))
    return x, dict(conditional=cond-approx,rollout=native-approx,inherited=native-cond)

def reduced_rank(xx, xy, rank=32):
    ridge = .03*xx.diagonal().mean().clamp_min(1.e-9)
    root = torch.linalg.cholesky(xx+torch.eye(len(xx))*ridge)
    whit = torch.linalg.solve_triangular(root,xy,upper=False)
    u,s,vh = torch.linalg.svd(whit,full_matrices=False)
    left = torch.linalg.solve_triangular(root.T,u[:,:rank],upper=True)*s[:rank]
    return left.contiguous(), vh[:rank].contiguous()

def main():
    records = json.loads((CAL/'manifest.json').read_text())['clips']
    train=[r for r in records if r['split']=='train']
    check=[r for r in records if r['split']=='check']
    if not train or not check or set((r['dataset'],r['scene']) for r in train)&set((r['dataset'],r['scene']) for r in check):
        raise ValueError('Need distinct training and check scenes')
    ds_count={r['dataset']:sum(a['dataset']==r['dataset'] for a in train) for r in train}
    moments={}
    for r in train:
        x,targets=dataset(r)
        for role,span in ROLES.items():
            inputs=x[:,span].flatten(0,1)
            if role not in moments:
                moments[role]=(torch.zeros(352,352),{k:torch.zeros(352,1024) for k in LABELS})
            xx,xy=moments[role]
            w=1/(len(inputs)*ds_count[r['dataset']])
            xx.addmm_(inputs.T,inputs,alpha=w)
            for label in LABELS:
                xy[label].addmm_(inputs.T,targets[label][:,span].flatten(0,1),alpha=w)
    weights={(label,role):reduced_rank(xx,xy[label]) for role,(xx,xy) in moments.items() for label in LABELS}
    OUT.mkdir(exist_ok=True,parents=True)
    tmp=OUT/'weights.pt.tmp'
    torch.save(weights,tmp)
    rows=[]
    for r in check:
        x,targets=dataset(r)
        for role,span in ROLES.items():
            d={k:v[:,span] for k,v in targets.items()}
            cond,inh=d['conditional'],d['inherited']
            total=d['rollout'].square().sum()
            row=dict(dataset=r['dataset'],scene=r['scene'],role=role,
                     conditional_energy_frac=(cond.square().sum()/total).item(),
                     inherited_energy_frac=(inh.square().sum()/total).item(),
                     cross_energy_frac=(2*(cond*inh).sum()/total).item())
            for label in LABELS:
                lft,rgt=weights[label,role]
                pred=(x[:,span]@lft)@rgt
                row[label+'_native_recovery']=(1-(d['rollout']-pred).square().sum()/total).item()
            rows.append(row)
    for role in ROLES:
        scene=[r for r in rows if r['role']==role]
        print(role,{k:round(np.mean([v[k] for v in scene]),4) for k in scene[0] if k.endswith(('_recovery','_frac'))},flush=True)
    out=OUT/'audit.json.tmp'
    out.write_text(json.dumps(dict(train_scenes=[(c['dataset'],c['scene']) for c in train],check_scenes=[(c['dataset'],c['scene']) for c in check],rank=32,ridge=.03,rows=rows),allow_nan=False,indent=2))
    out.replace(OUT/'audit.json')
    tmp.replace(OUT/'weights.pt')

if __name__=='__main__':
    torch.set_num_threads(int(os.environ.get('ROLLOUT_CPU_THREADS','3')))
    main()
