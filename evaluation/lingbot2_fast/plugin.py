"""Fast storage implementation for the existing causal bracket-corrected pose output."""
from functools import partial
import importlib.util
from pathlib import Path

from cache import FastCache

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('shadow_readout_policy', ROOT/'evaluation/lingbot2_shadow_fix/plugin.py')
shadow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shadow)


def install(model, name):
    reorder = name.endswith('_packed')
    base = name.removesuffix('_packed')
    configs = {'bracket_se3': ('bracket_se3',16,(2,2)), 'bracket_w8': ('bracket_se3',8,(2,2)),
               'bracket_2x4': ('bracket_se3',16,(2,4)), 'bracket_r4_3x4': ('bracket_se3',4,(3,4)),
               'bracket_r2_6x8': ('bracket_se3',2,(6,8)), 'full': ('full',16,(2,2)),
               'mixed': ('mixed',16,(2,2)), 'sparse': ('sparse',16,(2,2)),
               'bracket_shrink': ('bracket_shrink',16,(2,2))}
    mode,recent,tile = configs[base]
    shadow.install(model,mode,recent=recent,tile=tile)
    model.cache_factory = partial(FastCache,recent=recent,tile=tile,reorder=reorder)
    model.metadata['fused_spatial_cache'] = dict(recent=recent,tile=list(tile),reorder=reorder)
