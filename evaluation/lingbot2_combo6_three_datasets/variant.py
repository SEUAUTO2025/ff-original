import sys
from types import MethodType
from pathlib import Path
import torch

ROOT = Path('/root/autodl-tmp')
sys.path.insert(0, str(ROOT/'acc-research/experiments/lingbot2_history'))
from combo import PrunedStream, compact, read


def create_stream(model, **kwargs):
    if model._stream is not None:
        raise RuntimeError('Close existing stream first')
    model._stream = PrunedStream(model, **kwargs)
    return model._stream


def install(model):
    cfg = read(ROOT/'outputs/lingbot2_combo6/config.json')
    maps = ROOT/'outputs/lingbot2_training_free/maps'
    cuts = cfg['cuts_zero_based']
    assert cuts == [[6,6],[8,9]] and cfg['window'] == 48 and cfg['recent_full'] == 16
    model.pruning_skip = {i for a,b in cuts for i in range(a,b+1)}
    model.pruning_maps = {b:[v.to(model.device) for v in torch.load(
        maps/f'{a:02d}_{b:02d}_shared.pt', weights_only=True)] for a,b in cuts}
    model.cache_factory = compact
    model.create_stream = MethodType(create_stream, model)
    model.metadata['training_free_variant'] = cfg
