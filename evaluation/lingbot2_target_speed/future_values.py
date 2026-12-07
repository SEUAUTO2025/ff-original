"""Calibrate the values of completed patch pages to the attention reads of future frames."""
from pathlib import Path
from types import MethodType

import torch
import fast_region

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/lingbot2_future_values'


def install(model,name):
    objective,strength,width=name.split('_')
    readonly=objective.startswith('read')
    if readonly:
        objective=objective[4:]
    if objective not in ('response','token') or width!='384':
        raise ValueError(name)
    gain={'035':.35,'100':1.}[strength]
    data=torch.load(OUT/'corrections.pt',weights_only=True,map_location='cpu')
    change=(gain*data[objective]).to(model.device,dtype=torch.bfloat16)
    fast_region.install(model,'uniform_384')
    make_pool=model.cache_factory

    def corrected_pool(**kw):
        pool=make_pool(**kw)
        base=pool.pool
        shadow=[torch.empty_like(p) for p in base] if readonly else None
        if readonly:
            pool.transient_values=shadow
        commit=pool.commit
        def publish():
            pending=pool.pending
            if pending is None or len(pending['written'])!=pool.layers:
                return commit()
            page=pending['page']
            if pool.pool is not base:
                raise RuntimeError('Attempted commit from a transient attention view')
            values=torch.stack([p[page,1] for p in base]).transpose(1,2)
            updated=(values+torch.matmul(values,change)).transpose(1,2)
            for layer,target in enumerate(base if shadow is None else shadow):
                if shadow is not None:
                    source=base[layer]
                    target[page,0].copy_(source[page,0])
                    # Only newly committed special slots are observable. Their
                    # region can straddle the boundary between two special pages.
                    start=pool.count*pool.special
                    done=0
                    while done<pool.special:
                        pg,offset=divmod(start+done,pool.patches)
                        length=min(pool.special-done,pool.patches-offset)
                        rd=(pool.patch_pages+pg,slice(None),slice(offset,offset+length))
                        target[rd].copy_(source[rd])
                        done+=length
                target[page,1].copy_(updated[layer])
            commit()
        pool.commit=publish
        return pool
    model.cache_factory=corrected_pool
    if readonly:
        initial=model.create_stream
        def create(owner,**kw):
            stream=initial(**kw)
            online=stream._online
            def dispatch(frame,*,persistent):
                if persistent or stream._paged is None:
                    return online(frame,persistent=persistent)
                pool=stream._paged
                base=pool.pool
                pool.pool=pool.transient_values
                try:
                    return online(frame,persistent=False)
                finally:
                    pool.pool=base
            stream._online=dispatch
            return stream
        model.create_stream=MethodType(create,model)
    return model
