"""Use the existing compensated backbone for Key4's neural-frame path."""
import sys
from pathlib import Path

from ling_exp import Regional
from lingbot_map2.aggregator.stream import Stream

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'evaluation/lingbot2_pruning_kitti'))
from variant import PrunedStream, install


class PrunedBackend(PrunedStream, Stream):
    """Adapt the standalone pruning backend to the native stream interface."""


class PrunedRegional(Regional, PrunedBackend):
    """TrackingStream's super().online calls use PrunedStream on the same object."""


def configure(model, spec_path):
    install(model, spec_path)
    spec = model.metadata['pruning_spec']
    if 'history_correction' in spec:
        raise ValueError('The Key4 pruning path supports fixed correction matrices only')
    return PrunedRegional
