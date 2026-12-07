"""Time and score read-only cache changes at fixed resolution and keyframe schedules."""
import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEGACY = ROOT / 'evaluation/lingbot2_target_speed'
sys.path.insert(0, str(LEGACY))
import torch
from lingbot_map2 import load_model
import bench
import differential
import fast_region

OUT = ROOT / 'outputs/lingbot_speed_budget/cache_comparison'
INPUTS = ROOT / 'outputs/lingbot_pruning_guided/inputs'
CASES = [('kitti/07', 700), ('7scenes/chess_seq-03', 400),
         ('vbr/colosseo_train0_processed_aligned', 1024)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('policies', nargs='+',
                        choices=['native', 'current', 'cache', 'current_cache'])
    parser.add_argument('--steady', action='store_true', help='Same arrival IDs, longer unmodified history')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    weights = ROOT / 'weight/lingbot-map-v2-base-streaming'
    model = load_model(weights/'model_weights.pt', config=weights/'config.json', compile=True, depth=True)
    assert (model.width, model.height) == (512, 288)
    bench.OUT = OUT / 'runs'
    bench.LENGTH = 256
    group = 'long_prefix' if args.steady else 'clips'
    cases = [CASES[0], CASES[2]] if args.steady else CASES
    for source in [*HERE.glob('*.py'), LEGACY/'bench.py', LEGACY/'fast_region.py', LEGACY/'differential.py']:
        bench.LOADED_SOURCES[str(source.relative_to(ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
    warm = json.loads((bench.EVAL/'data/kitti/09/manifest.json').read_text())['images'][560:574]
    with torch.inference_mode():
        for policy in args.policies:
            if policy in ('current', 'current_cache'):
                differential.install(model, 'temporal_first_512')
            else:
                fast_region.install(model, 'native')
            if policy in ('cache', 'current_cache'):
                from ordinary_cache import attach
                attach(model)
            with model.create_stream(output_device='cuda') as stream:
                for i, p in enumerate(warm):
                    stream.online(model.prepare(p).to('cuda'), persistent=i<=8 or i==12)
            del stream
            gc.collect()
            for seq, start in cases:
                bench.WARM = (512 if seq.startswith('vbr/') else 320) if args.steady else 64
                manifests = INPUTS if '_seq-' in seq else bench.EVAL
                bench.run(model, policy, seq, start, group, manifests)


if __name__ == '__main__':
    main()
