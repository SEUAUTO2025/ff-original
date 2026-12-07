"""Install a pre-fitted second-stage geometry-weighted or matched control correction."""
import re
from types import MethodType

import torch
import differential
from rollout_correct import CalibratedRollout

OUT = differential.ROOT/"outputs/lingbot_spatial_recompute/geometry_correct"


def install(model,name):
    m=re.fullmatch(r"(euclid|pose|shuffle)32_(all|patch)_512",name)
    if m is None or (model.width,model.height)!=(512,288):
        raise ValueError(name)
    label,roles=m.groups()
    source=torch.load(OUT/"weights.pt",map_location="cpu",weights_only=True)
    weights={role:tuple(t.to(model.device,torch.bfloat16) for t in source[label,role]) for role in differential.ROLES}
    differential.install(model,"temporal_two_512")
    initial=model.create_stream
    def create(owner,**kw):
        stream=initial(**kw)
        stream.stage_transfer=CalibratedRollout(stream.stage_transfer,weights,roles)
        return stream
    model.create_stream=MethodType(create,model)
    return model
