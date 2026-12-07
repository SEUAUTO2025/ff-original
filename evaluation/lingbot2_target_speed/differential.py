"""Predict the change of a stage transition since the last exact key view."""
from pathlib import Path
from types import MethodType
import torch
import fast_region

ROOT=Path(__file__).resolve().parents[2]
DEFAULT_MAP=ROOT/'outputs/lingbot2_differential/maps.pt'
SCHEDULES={'short':[(7,8)],'mid':[(6,9)],'first':[(5,10)],
           'late':[(18,22)],'two':[(5,10),(12,16)],'all':[(5,10),(12,16),(18,22)]}
ROLES={'cam':slice(0,1),'reg':slice(1,5),'patch':slice(5,None)}


def contract(x, old, residual, weights, *, temporal):
    # Inputs x and old are in the same native image grid and camera gauge.
    compressed=x[...,::4].float()
    changes=compressed-old if temporal else compressed
    common=torch.cat((changes[...,0,::8],changes[...,1:5,::8].mean(-2),changes[...,5:,::8].mean(-2)),-1)
    chunks=[]
    for i,where in enumerate(ROLES.values()):
        local=changes[...,where,:]
        inp=torch.cat((local,common.unsqueeze(-2).expand(*local.shape[:-1],common.shape[-1])),dim=-1)
        chunks.append((inp.to(weights[i][0].dtype)@weights[i][0])@weights[i][1])
    delta=torch.cat(chunks,dim=-2).to(x.dtype)
    return x+delta+residual if temporal else x+delta


def design_all_roles(x):
    compact=x[...,::4].float()
    shared=torch.cat((compact[...,0,::8],compact[...,1:5,::8].mean(-2),compact[...,5:,::8].mean(-2)),-1)
    return torch.cat((compact,shared.unsqueeze(-2).expand(*compact.shape[:-1],shared.shape[-1])),-1)


def mixed_contract(x,old_design,residual,weights):
    design=(design_all_roles(x)-old_design).to(weights[0][0].dtype)
    pred=[]
    for where,(left,right) in zip(ROLES.values(),weights):
        pred.append((design[...,where,:]@left)@right)
    return x+torch.cat(pred,-2).to(x.dtype)+residual


class Differential:
    def __init__(self,schedule,mode,weights,*,equal_cost=False):
        self.ends={b:a for a,b in schedule}
        self.starts=dict(schedule)
        self.skipped={i for a,b in schedule for i in range(a,b+1)}
        self.mode=mode
        self.weights=weights
        self.equal_cost=equal_cost
        self.entries={}
        self.anchors={}

    def begin(self,layer,x):
        if layer in self.starts:
            self.entries[layer]=x[:,-1:].detach().clone()

    def finish(self,layer,y):
        if layer in self.ends:
            start=self.ends[layer]
            x=self.entries.pop(start)
            residual=(y[:,-1:]-x).contiguous()
            if self.equal_cost:
                old=design_all_roles(x)
                if self.mode=='role' and start!=5:
                    old[...,5:,:].zero_()
                    residual[...,5:,:].zero_()
            else:
                old=x[...,::4].float().contiguous()
            self.anchors[start]=(old,residual)

    def predict(self,layer,x):
        if layer not in self.starts:
            return x
        old,delta=self.anchors[layer]
        if self.mode=='static':
            return x+delta
        if self.equal_cost:
            return mixed_contract(x,old,delta,self.weights[layer])
        return contract(x,old,delta,self.weights[layer],temporal=self.mode=='temporal')


def install(model,name):
    mode,schedule_name,width=name.split('_')
    if mode not in ('temporal','absolute','static','role'):raise ValueError(name)
    schedule=SCHEDULES[schedule_name]
    if width not in ('512','448','384'):raise ValueError(name)
    if width in ('512','384'):
        fast_region.install(model,'native' if width=='512' else 'uniform_384')
    else:
        import uniform_budget
        uniform_budget.install(model,'w448')
    weights={}
    if mode!='static':
        fitted=torch.load(DEFAULT_MAP,map_location='cpu',weights_only=True)
        for a,b in schedule:
            weights[a]=[]
            for r in ROLES:
                use=mode if mode!='role' else ('absolute' if r=='patch' and a!=5 else 'temporal')
                weights[a].append(tuple(v.to(model.device,dtype=torch.bfloat16) for v in fitted[a,b,r,use]))
    initial=model.create_stream
    def create(owner,**kw):
        stream=initial(**kw)
        equal_cost=mode=='role' or (mode=='temporal' and (schedule_name,width)==('all','448'))
        stream.stage_transfer=Differential(schedule,mode,weights,equal_cost=equal_cost)
        return stream
    model.create_stream=MethodType(create,model)
    return model
