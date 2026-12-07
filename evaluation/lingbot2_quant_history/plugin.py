"""Transient reads use BF16 representatives, persistent reads reconstruct omitted patches."""
from functools import partial
import importlib.util
from pathlib import Path
from quant_cache import QuantCache

root=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('quant_shadow_readout',root/'evaluation/lingbot2_shadow_fix/plugin.py')
shadow=importlib.util.module_from_spec(spec)
spec.loader.exec_module(shadow)


def install(model,name):
    recent,tile={'bracket_se3':(16,(2,2)),'bracket_w8':(8,(2,2)),'bracket_2x4':(16,(2,4))}[name]
    shadow.install(model,'bracket_se3',recent=recent,tile=tile)
    model.cache_factory=partial(QuantCache,recent=recent,tile=tile)
    model.metadata['quant_history']=dict(recent=recent,tile=list(tile),old_detail_dtype='int8',
                                         old_detail_scale='bf16/token/head/bank',representatives='bf16')
