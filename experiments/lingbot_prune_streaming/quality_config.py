"""Shared old-map baselines and frozen budgets for the streaming correction study."""
import hashlib
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/lingbot_prune_streaming'
OLD = ROOT / 'outputs/lingbot2_training_free'
sys.path.insert(0, str(ROOT / 'acc-research/experiments/lingbot2_training_free'))
from campaign import configure

CUTS = {12: [(5, 10)], 16: [(5, 10), (13, 14)]}


def fingerprint(f):
    return f'{f.name}:{hashlib.sha256(f.read_bytes()).hexdigest()}'


def configure_base(model, budget):
    cuts = CUTS[budget]
    maps = {}
    sources = []
    for begin, end in cuts:
        path = OLD / 'maps' / f'{begin:02}_{end:02}_shared.pt'
        weights = torch.load(path, weights_only=True, map_location='cpu')
        assert len(weights) == 1 and tuple(weights[0].shape) == (1024, 1024)
        maps[end] = weights
        sources.append(fingerprint(path))
    configure(model, {'cuts': cuts}, maps)
    assert len(model.pruning_skip) * 2 == budget
    return sources
