"""Collect all independent frozen sidecar proposals for a diagnostic of attainable routing quality."""
from types import MethodType

import torch

import fast_region
from post_neural import HEIGHT, WIDTH, refine
from grid import SIZES


def install(model, label):
    if label != 'all_384':
        raise ValueError(label)
    fast_region.install(model, 'uniform_384')
    original = model.create_stream

    def create(owner, **kwargs):
        stream = original(**kwargs)
        forward = stream.online
        groups = torch.arange(48, device=owner.device).reshape(24, 2)
        stream.coarse_depth_read = None
        stream.selected = groups.flatten()
        step = 0

        def online(frame, *, persistent=True):
            nonlocal step
            pred = forward(frame, persistent=persistent)
            index = step
            step += 1
            if pred is None:
                return None
            z = pred['depth'][-1].reshape(HEIGHT, WIDTH)
            stream.coarse_depth_read = z
            # Keep benchmark warm-up light. The branch never writes state. Archive
            # every read on the exact phase-rotated sampler used by bench.run.
            measured = index - 64
            if persistent or measured < 0 or measured % 4 != (measured // 4) % 4:
                return pred
            rgb = owner.prepare(frame)[0,-1].to(owner.device)
            result = z.clone()
            for group in groups:
                alt = refine(owner._native.aggregator, rgb, z, group, SIZES[384])
                iy = group[:,None,None]//8*48 + torch.arange(48,device=z.device)[None,:,None]
                ix = group[:,None,None]%8*64 + torch.arange(64,device=z.device)[None,None,:]
                result[iy,ix] = alt[iy,ix]
            pred['depth'] = result.reshape_as(pred['depth'])
            return pred

        stream.online = online
        return stream

    model.create_stream = MethodType(create, model)
    return model
