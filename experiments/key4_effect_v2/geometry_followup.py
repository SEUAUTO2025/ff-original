"""Acquire prospective clips only when the discovery criterion has passed."""
from argparse import Namespace
from pathlib import Path
import importlib.util
import json
ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/'outputs/key4_effect_v2/geometry'

def run(model):
    if not (DEST/'advance').exists():
        return
    spec=importlib.util.spec_from_file_location('geometry_disjoint_extract', ROOT/'experiments/key4_refresh_value/extract.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for job in json.loads((DEST/'prospective_clips.json').read_text())['jobs']:
        args=Namespace(**job,eager=False)
        args.manifest, args.output=Path(args.manifest),Path(args.output)
        if not args.output.exists():
            model=module.run(args,model)
            assert model._stream is None
