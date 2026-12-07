"""One directional correction to the frozen stage transition from the last two exact online keys."""
import json
from types import MethodType

import torch
import differential

AUDIT=differential.ROOT/'outputs/lingbot2_differential/temporal_secant_audit.json'
RIDGE=.2
TRUST=.75


def frozen(delta,weights):
    parts=[]
    for span,(left,right) in zip(differential.ROLES.values(),weights):
        parts.append((delta[...,span,:].to(left.dtype)@left)@right)
    return torch.cat(parts,-2)


def normalized_direction(delta):
    # 64 local channels + 24 shared descriptor channels. Regularize each semantic role separately.
    short=delta[...,::4].float()
    energy=short.square().sum(-1,keepdim=True)
    pieces=[]
    for span in differential.ROLES.values():
        n=energy[...,span,:]
        pieces.append(short[...,span,:]/(n+RIDGE*n.mean(-2,keepdim=True)+1.e-6))
    return torch.cat(pieces,-2)


def coefficient(delta,direction):
    return (delta[...,::4].float()*direction).sum(-1,keepdim=True).clamp(-TRUST,TRUST)


class Secant(differential.Differential):
    def __init__(self,schedule,weights,gain):
        super().__init__(schedule,'temporal',weights)
        self.gains=gain if isinstance(gain,tuple) else (gain,)*3
        self.scale=None

    def finish(self,layer,y):
        if layer not in self.ends:return
        start=self.ends[layer]
        x=self.entries.pop(start)
        current=differential.design_all_roles(x)
        transition=(y[:,-1:]-x).contiguous()
        if start in self.anchors:
            prior,prior_transition,_,_=self.anchors[start]
            difference=current-prior
            error=transition-prior_transition-frozen(difference,self.weights[start]).to(x.dtype)
            direction=normalized_direction(difference)
        else:
            direction=current[...,::4].new_zeros(current[...,::4].shape)
            error=torch.zeros_like(transition)
        if self.scale is None:
            self.scale=torch.cat([torch.full_like(error[...,span,:1],g)
                                  for span,g in zip(differential.ROLES.values(),self.gains)],-2)
        self.anchors[start]=(current,transition,direction,(error*self.scale).contiguous())

    def predict(self,layer,x):
        if layer not in self.starts:return x
        old,transition,direction,error=self.anchors[layer]
        difference=differential.design_all_roles(x)-old
        baseline=x+frozen(difference,self.weights[layer]).to(x.dtype)+transition
        return baseline+coefficient(difference,direction).to(error.dtype)*error


def install(model,name):
    mode,gap,width=name.split('_')
    if mode not in ('adapt','wrong','zero') or (gap,width)!=('first','384'):
        raise ValueError(name)
    gain=json.loads(AUDIT.read_text())['selected_role_gains']
    sign={'adapt':1.,'wrong':-1.,'zero':0.}[mode]
    signed_gain=tuple(sign*gain[r] for r in differential.ROLES)
    differential.install(model,'temporal_first_384')
    setup=model.create_stream
    def create(owner,**kw):
        stream=setup(**kw)
        stream.stage_transfer=Secant(differential.SCHEDULES[gap],stream.stage_transfer.weights,signed_gain)
        return stream
    model.create_stream=MethodType(create,model)
    return model
