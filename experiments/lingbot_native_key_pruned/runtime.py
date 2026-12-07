"""Full native keyframe updates and calibrated block pruning on transient reads."""
import hashlib
import json
from pathlib import Path
import sys
from types import MethodType

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "baseline/lingbot-map-v2"))
sys.path.insert(0, str(ROOT / "evaluation/lingbot2_pruning_kitti"))
from lingbot_map2.aggregator.stream import Stream
from variant import PrunedStream, install as install_pruned


class NativeKeyPrunedStream(PrunedStream, Stream):
    def __init__(self, model, **kwargs):
        super().__init__(model, **kwargs)
        # The full native initializer allocates one physical slot per global block.
        # Every ordinary read must address the original slot for its layer.
        layers = len(model._native.aggregator.global_blocks)
        self.cache_index = {stage: stage for stage in range(layers)}
        self.tracking_stats = dict(
            key_arrivals=0, read_arrivals=0, key_removed_blocks=0,
            ordinary_removed_blocks=2 * len(self.skip),
            persistent_global_layers=layers, ordinary_global_layers=layers - len(self.skip),
        )

    def _online(self, frame, *, persistent):
        if persistent:
            return Stream._online(self, frame, persistent=True)
        return PrunedStream._online(self, frame, persistent=False)

    def online(self, frame, *, persistent=True):
        count, camera = self._count, self._camera
        result = Stream.online(self, frame, persistent=persistent)
        if not persistent and (
            self._count != count or self._camera is not camera
            or self._paged.count != count or self._paged.pending is not None
        ):
            raise RuntimeError("A transient read changed committed state")
        self.tracking_stats["key_arrivals" if persistent else "read_arrivals"] += 1
        return result


def _create_stream(model, **kwargs):
    if model._stream is not None:
        raise RuntimeError("Close the active stream before creating another")
    model._stream = NativeKeyPrunedStream(model, **kwargs)
    return model._stream


def install(model, spec_path):
    """Install role-dependent execution on a loaded original streaming checkpoint."""
    if model._stream is not None:
        raise RuntimeError("Cannot install pruning on an active stream")
    if (model.width, model.height, model.config.scale_frames) != (512, 288, 8):
        raise ValueError("Read calibration requires 512x288 inputs and the eight-frame prefix")
    path = Path(spec_path).resolve()
    contents = path.read_bytes()
    spec = json.loads(contents)
    if spec["kind"] != "typed" or "history_correction" in spec:
        raise ValueError("Transient reads require static special/patch compensation maps")
    hashes = [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in spec["maps"]]
    if "map_sha256" in spec and hashes != spec["map_sha256"]:
        raise ValueError(f"Compensation matrix checksum mismatch in {path}")
    if ("checkpoint_sha256" in spec and
            spec["checkpoint_sha256"] != model.metadata["checkpoint_sha256"]):
        raise ValueError("Read calibration and model checkpoint differ")
    install_pruned(model, path)
    for pair in model.pruning_maps.values():
        if len(pair) != 2 or any(m.shape != (1024, 1024) or m.dtype != torch.float32 for m in pair):
            raise ValueError("Expected a pair of 1024x1024 FP32 compensation matrices")
    model.create_stream = MethodType(_create_stream, model)
    model.metadata["native_key_pruned"] = dict(
        key_removed_blocks=0, ordinary_removed_blocks=spec["blocks"], cuts=spec["cuts"],
        ordinary_spec=str(path), spec_sha256=hashlib.sha256(contents).hexdigest(),
        map_sha256=hashes, method=spec["method"], physical_cache_layers=24,
    )
    return model
