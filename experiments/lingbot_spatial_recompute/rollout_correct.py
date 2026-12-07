"""Correct a two-stage shortcut on its actual second-stage input. Original heads and keyframes are used."""
import re
from types import MethodType

import torch
import differential

OUT = differential.ROOT/'outputs/lingbot_spatial_recompute/rollout'

def local_design(compact_difference, shared):
    shared = shared.unsqueeze(-2).expand(*compact_difference.shape[:-1], shared.shape[-1])
    return torch.cat((compact_difference, shared), dim=-1)

class CalibratedRollout:
    def __init__(self, base, weights, roles):
        self.base = base
        self.starts = base.starts
        self.skipped = base.skipped
        self.roles = roles
        self.weights = weights

    def begin(self, layer, x):
        self.base.begin(layer, x)

    def finish(self, layer, y):
        self.base.finish(layer, y)

    def predict(self, layer, x):
        cheap = self.base.predict(layer, x)
        if layer != 12:
            return cheap
        old, _ = self.base.anchors[12]
        delta = x[..., ::4].float() - old
        shared = torch.cat((delta[..., 0, ::8], delta[..., 1:5, ::8].mean(-2),
                            delta[..., 5:, ::8].mean(-2)), dim=-1)
        features = local_design(delta, shared)
        updates = []
        for name, span in differential.ROLES.items():
            z = cheap[...,span,:]
            if name == 'patch' or self.roles == 'all':
                left, right = self.weights[name]
                correction = (features[...,span,:].to(left.dtype) @ left) @ right
                z = z + correction.to(z.dtype)
            updates.append(z)
        return torch.cat(updates, dim=-2)

def install(model, name):
    m = re.fullmatch(r'(conditional|rollout|inherited)(16|32)_(all|patch)_512', name)
    if m is None or (model.width, model.height) != (512, 288):
        raise ValueError(name)
    label, rank, roles = m.groups()
    source = torch.load(OUT/'weights.pt',map_location='cpu',weights_only=True)
    weights = {}
    for role in differential.ROLES:
        left, right = source[label,role]
        weights[role] = (left[:, :int(rank)].contiguous().to(model.device, torch.bfloat16),
                         right[:int(rank)].contiguous().to(model.device, torch.bfloat16))
    differential.install(model, 'temporal_two_512')
    create_base = model.create_stream
    def create(owner, **kwargs):
        stream = create_base(**kwargs)
        stream.stage_transfer = CalibratedRollout(stream.stage_transfer, weights, roles)
        return stream
    model.create_stream = MethodType(create, model)
    return model
