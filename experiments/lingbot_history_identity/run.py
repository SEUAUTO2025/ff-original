"""Does within-cell historical patch identity matter at equal read budget?"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEGACY = ROOT / 'evaluation/lingbot2_target_speed'
sys.path.insert(0, str(LEGACY))
from lingbot_map2 import load_model
from lingbot_map2.utils.load_fn import uniform_keyframe_ids
import torch
import bench
import fast_region
import numpy as np

OUT = ROOT/'outputs/lingbot_history_identity'
CASES = [('7scenes/office', 256), ('7scenes/chess_seq-03', 400), ('7scenes/redkitchen_seq-03', 384)]
POLICIES = ('native','unique','shuffle','redundant')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('policies', nargs='+', choices=POLICIES)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    weights = ROOT/'weight/lingbot-map-v2-base-streaming'
    model = load_model(weights/'model_weights.pt', config=weights/'config.json', compile=True, depth=True)
    assert (model.width, model.height) == (512, 288)
    bench.OUT = OUT/'runs'
    bench.WARM, bench.LENGTH = 64, 192
    for source in [*HERE.glob('*.py'), LEGACY/'bench.py', ROOT/'experiments/lingbot_speed_budget/ordinary_cache.py']:
        bench.LOADED_SOURCES[str(source.relative_to(ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
    warm = json.loads((bench.EVAL/'data/kitti/09/manifest.json').read_text())['images'][560:574]
    fast_region.install(model, 'native')
    with torch.inference_mode():
        with model.create_stream(output_device='cuda') as stream:
            for i,p in enumerate(warm):
                stream.online(model.prepare(p).to('cuda'),persistent=i<=8 or i==12)
        del stream
        for policy in args.policies:
            for seq, start in CASES:
                if (bench.OUT/'clips'/policy/seq/'meta.json').exists():
                    continue
                manifests = ROOT/'outputs/lingbot_pruning_guided/inputs' if '_seq-' in seq else bench.EVAL
                fast_region.install(model, 'native')
                if policy != 'native':
                    from identity_cache import attach
                    masks = OUT/'masks'/f'{seq.split("/")[-1]}.npz'
                    with np.load(masks) as data:
                        meta = json.loads((manifests/'data'/seq/'manifest.json').read_text())
                        prefix = start - bench.WARM
                        stored = set(range(prefix,prefix+8))
                        stored.update(i for i in uniform_keyframe_ids(meta['frames'],prefix=8)
                                      if prefix <= i < start + bench.LENGTH)
                        assert np.array_equal(data['ids'],sorted(stored)), seq
                    attach(model, masks, policy, start-bench.WARM, recent=1)
                gc.collect()
                bench.run(model,policy,seq,start,'clips',manifests)


if __name__ == '__main__':
    main()
