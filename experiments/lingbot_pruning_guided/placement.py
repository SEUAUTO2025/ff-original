"""Native-resolution read-only shortcuts at positions chosen by the earlier pruning study."""
import json
from pathlib import Path
from types import MethodType

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/lingbot_pruning_guided'
PRUNING = ROOT / 'outputs/lingbot2_pruning_kitti/layouts/12.json'
LONG_RUN = ROOT / 'outputs/lingbot2_training_free/long_summary.json'
PROTECTED = {0, 4, 11, 17, 23}


def schedules():
    original = json.loads(PRUNING.read_text())
    long_study = json.loads(LONG_RUN.read_text())
    plans = {f'old{i}': tuple(map(tuple, row['cuts'])) for i, row in enumerate(original)}
    if len(plans) != 8:
        raise ValueError('Unexpected earlier 12-block candidate roster')
    for row in long_study:
        candidate = row['candidate']
        n = candidate['blocks_removed']
        if n in (6, 8):
            plans[f'core{n}'] = tuple(map(tuple, candidate['cuts']))
    plans.update(
        local12=((6, 10), (14, 14)),
        control12=((5, 9), (14, 14)),
        split12=((5, 9), (10, 10)),
        split33=((5, 7), (8, 10)),
    )
    for name, spans in plans.items():
        expected = int(name[4:]) if name.startswith('core') else 12
        layers = [i for a, b in spans for i in range(a, b + 1)]
        if (2 * len(layers) != expected or layers != sorted(set(layers)) or
                not all(0 <= a <= b < 24 for a, b in spans) or set(layers) & PROTECTED):
            raise ValueError(f'Invalid stage intervals in {name}: {spans}')
    return plans


def install(model, name):
    import torch
    import differential
    import fast_region

    tag, _, width = name.rpartition('_')
    plans = schedules()
    if width != '512' or (model.width, model.height) != (512, 288) or tag not in plans:
        raise ValueError(f'Unsupported pruning-guided shortcut {name}')
    schedule = plans[tag]
    # The legacy one-segment run can start even before the new segments finish calibration.
    source = differential.DEFAULT_MAP if tag == 'old0' else OUT / 'maps.pt'
    maps = torch.load(source, map_location='cpu', weights_only=True)
    weights = {
        a: [tuple(factor.to(model.device, dtype=torch.bfloat16)
                  for factor in maps[a, b, role, 'temporal']) for role in differential.ROLES]
        for a, b in schedule
    }
    fast_region.install(model, 'native')
    initial = model.create_stream

    def create(owner, **kwargs):
        stream = initial(**kwargs)
        stream.stage_transfer = differential.Differential(schedule, 'temporal', weights)
        return stream

    model.create_stream = MethodType(create, model)
    return model
