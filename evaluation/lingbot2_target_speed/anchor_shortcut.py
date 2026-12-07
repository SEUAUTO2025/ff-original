"""Pair same-scene initialization with a single calibrated transient span."""
from types import MethodType

import torch

import bootstrap
from differential import DEFAULT_MAP, Differential, ROLES, SCHEDULES


def install(model,name):
    mode,schedule_name,width=name.split('_')
    if schedule_name!='first' or width!='384' or mode not in ('response','plain','pooled','full'):
        raise ValueError(name)
    schedule=SCHEDULES[schedule_name]
    fitted=torch.load(DEFAULT_MAP,map_location='cpu',weights_only=True)
    weights={a:[tuple(value.to(model.device,dtype=torch.bfloat16) for value in fitted[a,b,role,'temporal'])
                for role in ROLES] for a,b in schedule}
    del fitted
    if mode=='full':
        import full_anchor_pages
        full_anchor_pages.install(model,'full_384')
    else:
        bootstrap.install(model,f'{mode}_{width}')
    make=model.create_stream
    def create(owner,**kw):
        stream=make(**kw)
        transfer=Differential(schedule,'temporal',weights)
        if mode=='full':
            original=stream._online
            def online(frame,*,persistent):
                # A committed live-resolution frame must exist before using its transitions.
                if persistent and stream.ready and getattr(stream,'stage_transfer',None) is None:
                    stream.stage_transfer=transfer
                    stream._online=original
                return original(frame,persistent=persistent)
            stream._online=online
        else:
            stream.stage_transfer=transfer
        return stream
    model.create_stream=MethodType(create,model)
    return model
