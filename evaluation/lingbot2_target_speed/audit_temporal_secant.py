"""Select only the scalar adaptation strength on the old calibration split. Test once on held-out rooms."""
import json
import math
from pathlib import Path
import numpy as np
import torch
import differential
from fit_differential import read_state,dataset_balancing,SOURCE
from temporal_secant import RIDGE,TRUST,AUDIT,coefficient,normalized_direction,frozen,Secant


def clip_terms(i,weights):
    h=read_state(i)
    x=h[5].float()
    r=h[11].float()-x
    design=differential.design_all_roles(x)
    # Prefix [0,7] is one exact submission; one previous key is required. Simulate exact submissions
    # after the prefix at 8,12,16,20,24. All three post-key offsets are excluded from updates.
    curr=torch.arange(8,25,4)
    prev=torch.cat((torch.tensor([7]),curr[:-1]))
    targets=curr[:,None]+torch.arange(1,4)[None]
    direction=design[curr]-design[prev]
    error_at_key=r[curr]-r[prev]-frozen(direction,weights).float()
    query=design[targets]-design[curr,None]
    estimate=frozen(query,weights).float()+r[curr,None]
    error=r[targets]-estimate
    corr=coefficient(query,normalized_direction(direction)[:,None])*error_at_key[:,None]
    data={}
    for role,sl in differential.ROLES.items():
        e=error[...,sl,:];c=corr[...,sl,:]
        base=e.square().sum().item()
        data[role]=[float((e*c).sum().item()/base),float(c.square().sum().item()/base)]
    return data


def aggregate(rows,ids,records):
    ww=dataset_balancing(records,ids)
    datasets=len(set(records[i]['dataset'] for i in ids))
    return {role:sum(np.array(rows[i][role])*ww[i]/datasets for i in ids) for role in differential.ROLES}


def synthetic(weights):
    torch.manual_seed(314)
    x0=torch.randn(1,1,17,1024);s=torch.randn_like(x0)*.3
    x1=x0+s;u=x1+s*.5
    r0=torch.randn_like(x0); drift=torch.randn_like(x0)*.15
    d=differential.design_all_roles(x1)-differential.design_all_roles(x0)
    r1=r0+frozen(d,weights).float()+drift
    q=differential.design_all_roles(u)-differential.design_all_roles(x1)
    truth=u+r1+frozen(q,weights).float()+.5*drift
    out={}
    for name,g in [('adapt',1),('zero',0),('wrong',-1)]:
        a=Secant([(5,10)],{5:weights},g)
        a.begin(5,x0);a.finish(10,x0+r0)
        a.begin(5,x1);a.finish(10,x1+r1)
        before=[b.clone() for b in a.anchors[5]]
        y=a.predict(5,u)
        assert all(torch.equal(b,v) for b,v in zip(before,a.anchors[5]))
        out[name]=float((y-truth).square().mean())
    assert out['adapt']<out['zero']<out['wrong']
    return out


def main():
    torch.set_num_threads(2)
    records=json.loads((SOURCE/'manifest.json').read_text())['calibration']
    split=json.loads((differential.DEFAULT_MAP.parent/'teacher_audit.json').read_text())
    train=split['training_clips'];held=split['heldout_clips']
    scenes=lambda ids:{(records[i]['dataset'],records[i]['scene']) for i in ids}
    assert not scenes(train)&scenes(held)
    maps=torch.load(differential.DEFAULT_MAP,weights_only=True,map_location='cpu')
    w=[tuple(t.bfloat16() for t in maps[5,10,r,'temporal']) for r in differential.ROLES]
    rows={}
    for i in train:rows[i]=clip_terms(i,w)
    pre=aggregate(rows,train,records)
    # Also preserve the initial common-gain audit for transparent reporting.
    raw=float(sum(x[0] for x in pre.values())/max(1e-20,sum(x[1] for x in pre.values())))
    gain=float(np.clip(raw,0.,1.))
    gains={role:float(np.clip(b/max(c,1e-20),0.,1.)) for role,(b,c) in pre.items()}
    for i in held:rows[i]=clip_terms(i,w)
    def score(ids,role_gains):
        terms=aggregate(rows,ids,records)
        out={}
        for r,(b,c) in terms.items():
            g=role_gains[r]
            out[r]={'zero':1.,'adapt':1-2*g*b+g*g*c,'wrong':1+2*g*b+g*g*c}
        return out
    out={'selected_role_gains':gains,'initial_shared_gain':gain,'train_n':len(train),'holdout_n':len(held),
         'train_scenes':len(scenes(train)),'holdout_scenes':len(scenes(held)),
         'shrinkage_selection':'Three direct least-squares coefficients in [0,1] fitted using only old training clips. Normalized frozen MSE per role/clip; equal per scene/source. Global pilot preceded role-specific coefficients; the same offline holdouts were reported for both.',
         'ridge':RIDGE,'trust':TRUST,'history':1,'gap':[5,10],'training_ratio_to_frozen':score(train,gains),
         'holdout_ratio_to_frozen':score(held,gains),'synthetic_mse':synthetic(w),
         'initial_shared_gain_holdout':score(held,dict.fromkeys(differential.ROLES,gain)),
         'holdout_by_dataset':{k:score([i for i in held if records[i]['dataset']==k],gains)
                               for k in sorted(set(records[i]['dataset'] for i in held))},
         'scope':'Archived 512-width dense-teacher states, 16 fixed patch samples, simulated key schedule 7/8/12/16/20/24; teacher archive actually computed all frames persistently. These are feature-space errors, not task metrics.'}
    AUDIT.write_text(json.dumps(out,indent=2,allow_nan=False));print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':main()
