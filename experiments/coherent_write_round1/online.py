"""Test a fixed causal allocation in real Key4 only after the single-read intervention supports it."""
import gc
import json
import os
import sys
from pathlib import Path
import cv2
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/prefix_writer_round1'))
from prefix import FULL, GROUPS, masked
from run import get_inputs, gpu_only, load_model, run_one

OUT = ROOT / 'outputs/write_value_round1/coherence'
LOCK = json.loads((OUT / 'deployment_plan.json').read_text())


class PageSchedule:
    def __init__(self, stream, rule):
        self.stream = stream
        self.group, self.phase = rule.split('_')
        self.frame = None

    def remember(self, prediction):
        pool = self.stream._paged
        masked(pool)
        # pool.begin() keeps the eight anchors, then logical times >= count+1-window.
        # Keep the newest two writes plus the current query and any boundary singleton exact.
        lower = max(pool.scale, pool.count + 1 - pool.window)
        first = lower + (lower - pool.scale) % 2
        exclusive = pool.count - 2
        pool.visibility.clear()
        for older in range(first, exclusive - 1, 2):
            a, b = (older, older + 1) if self.phase == 'a' else (older + 1, older)
            if self.group == 'aligned':
                pool.visibility[b] = GROUPS['shallow']
            elif self.group == 'split':
                pool.visibility[a] = GROUPS['shallow'] | GROUPS['middle']
                pool.visibility[b] = GROUPS['shallow'] | GROUPS['deep']
            else:
                raise ValueError(self.group)


def run():
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    weights = ROOT / 'weight/lingbot-map-v2-base-streaming'
    model = load_model(weights / 'model_weights.pt', config=weights / 'config.json', compile=True,
                       depth=True, max_frames=1024, device='cuda')
    model.warmup(get_inputs(model, 'kitti/07', 10)[0]['images'][:10], output_device='cuda')
    for seq in LOCK['scenes']:
        base = OUT / 'online' / seq.replace('/', '-')
        inputs = get_inputs(model, seq, LOCK['frames'])
        for rep in (0, 1):
            folder = base / f'r{rep}'
            folder.mkdir(parents=True, exist_ok=True)
            ref = folder / 'age4.npz'
            if rep and not ref.exists():
                os.link(base / 'r0/age4.npz', ref)
            order = LOCK['policies'] if rep == 0 else reversed(LOCK['policies'])
            for policy in order:
                if rep and policy == 'age4' and ref.exists() and not (folder / 'age4.json').exists():
                    ref.unlink()
                factory = None if policy == 'age4' else lambda stream: PageSchedule(stream, policy)
                run_one(model, seq, inputs, policy, folder, 1, writer_factory=factory)
                gc.collect()
                torch.cuda.empty_cache()
        del inputs
        gc.collect()
        torch.cuda.empty_cache()
    gpu_only()
    (OUT / 'online/GPU_done').touch()


if __name__ == '__main__':
    run()
