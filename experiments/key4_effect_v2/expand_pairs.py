"""Independent discovery and blind clips for learning the adaptive refresh policy."""
import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/key4_effect_v2'
DATA = ROOT / 'evaluation/lingbot2_vs_abot_20261130/data'
SPLITS = (
    ('train_pairs', ('kitti/06', '7scenes/stairs', 'vbr/ciampino_train1_processed_aligned'), (95, 255), 72),
    ('test_pairs', ('kitti/08', '7scenes/office', 'vbr/colosseo_train0_processed_aligned'), (511,), 96),
)

def plan():
    jobs = []
    for split, sequences, starts, length in SPLITS:
        for seq in sequences:
            for start in starts:
                jobs.append(dict(manifest=str(DATA / seq / 'manifest.json'),
                                 output=str(OUT / split / f"{seq.replace('/', '-')}_{start}.npz"),
                                 start=start, length=length, gap=12))
    (OUT / 'pairs_plan.json').write_text(json.dumps(dict(jobs=jobs), indent=2))
    return jobs

def run(model):
    spec = importlib.util.spec_from_file_location('disjoint_key4_pair_extract', ROOT / 'experiments/key4_refresh_value/extract.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for job in plan():
        args = argparse.Namespace(**job, eager=False)
        args.manifest, args.output = Path(args.manifest), Path(args.output)
        if args.output.is_file():
            continue
        print('COLLECT_PAIRS', args.output.name, flush=True)
        model = mod.run(args, model=model)
        assert model._stream is None

if __name__ == '__main__':
    plan()
