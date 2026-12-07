"""B14 persistent updates with the original B16 stage-12 map on ordinary reads.

The cache layout is always B14's 17 retained global layers. A read skips stage
12 but does not renumber any cache slot. Its incomplete temporary append is
rolled back by PrunedStream.online; every committed append still writes all
17 layers. Native camera/depth heads and their precision are unchanged.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from types import MethodType

import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "baseline/lingbot-map-v2"))
sys.path.insert(0, str(ROOT / "evaluation/lingbot2_pruning_kitti"))
from variant import install as install_variant
from campaign_stream import PrunedStream

ARCHIVE = ROOT / "outputs/lingbot2_pruning_limit_resume"
B14_SPEC = ARCHIVE / "specs/b14_01-01_05-10_typed_rollout_dense_v1.json"
B16_SPEC = ARCHIVE / "specs/b16_01-01_05-10_12-12_typed_rollout_dense_v1.json"
KEY_CUTS = [[1, 1], [5, 10]]
READ_CUTS = [*KEY_CUTS, [12, 12]]
KEY_SKIP = frozenset(stage for a, b in KEY_CUTS for stage in range(a, b + 1))
READ_SKIP = KEY_SKIP | {12}
EXPECTED_MAP_HASHES = (
    "07b8f87ed7ea05253f09141d9f58c5420d48d4f574181de5168118ac83d5e9b1",
    "40d5e8220bdea56877ffa1023acb65c3c9854031d198244b974c6fa603f1aeca",
    "2dbd0b5cc9ab0f7d6bd7434725571dd9798881ffe5102531f928a5973da9c65b",
)
EXPECTED_CHECKPOINT_HASH = "d3ae62a09d3caaeb0947c4372f6fb23a4c0e85304867fa9702948ba030310e27"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked_specs():
    """Read-only validation of the exact historical B14/B16 baseline maps."""
    key_spec = json.loads(B14_SPEC.read_text())
    read_spec = json.loads(B16_SPEC.read_text())
    for spec, cuts, blocks in ((key_spec, KEY_CUTS, 14), (read_spec, READ_CUTS, 16)):
        if (spec.get("cuts") != cuts or spec.get("blocks") != blocks or spec.get("kind") != "typed"
                or spec.get("method") != "rollout_dense_v1" or "history_correction" in spec):
            raise ValueError("Hybrid runtime requires the fixed original dense B14 and stage-12 B16 specifications")
        if len(spec["maps"]) != len(cuts):
            raise ValueError("Wrong number of typed compensation maps")
    if [str(Path(p).resolve()) for p in key_spec["maps"]] != [str(Path(p).resolve()) for p in read_spec["maps"][:2]]:
        raise ValueError("B14 and B16 prefixes do not reference the same frozen maps")
    actual = tuple(sha(path) for path in read_spec["maps"])
    if actual != EXPECTED_MAP_HASHES:
        raise ValueError(f"Original compensation weights changed: {actual}")
    for blocks, spec in ((14, key_spec), (16, read_spec)):
        ready = json.loads((ARCHIVE / "state_calibration/dense" / f"b{blocks}_ready.json").read_text())
        if (ready["cuts"] != spec["cuts"] or ready["policy"] != "dense"
                or tuple(ready["sha256"]) != EXPECTED_MAP_HASHES[:len(spec["maps"])]) :
            raise ValueError("Dense calibration identity does not match its frozen specification")
    return key_spec, read_spec


class HybridStream(PrunedStream):
    """Role-dependent stage execution with a single, fixed B14 state layout."""
    def __init__(self, model, **kwargs):
        if set(model.pruning_skip) != KEY_SKIP:
            raise ValueError("Construct the stream with B14's fixed physical cache layout")
        super().__init__(model, **kwargs)
        expected = {stage: slot for slot, stage in enumerate(stage for stage in range(24) if stage not in KEY_SKIP)}
        if self.cache_index != expected or len(self.cache_index) != 17:
            raise RuntimeError("Unexpected physical cache mapping")
        self.tracking_stats = dict(
            key_arrivals=0, read_arrivals=0, key_stage12_invocations=0,
            key_stage12_frames=0, ordinary_stage12_skips=0,
            key_removed_blocks=14, ordinary_removed_blocks=16,
            persistent_global_layers=17, ordinary_written_global_layers=16,
            original_stage12_cache_slot=self.cache_index[12],
            initialization="all eight prefix frames use B14",
            state_policy="B14 commit; B16 temporary reads roll back",
        )

    def online(self, frame, *, persistent=True):
        # Leave cache_index untouched: later global layers must retain their
        # B14 slot numbers even while stage 12 is omitted on an ordinary read.
        self.skip = set(KEY_SKIP if persistent else READ_SKIP)
        previous_count = self._count
        previous_camera = self._camera
        try:
            result = super().online(frame, persistent=persistent)
            if persistent:
                self.tracking_stats["key_arrivals"] += 1
                if result is not None:
                    self.tracking_stats["key_stage12_invocations"] += 1
                    self.tracking_stats["key_stage12_frames"] += len(result["frame_indices"])
            else:
                # The parent finally block has already called rollback here.
                if (self._count != previous_count or self._camera is not previous_camera
                        or self._paged is None or self._paged.pending is not None):
                    raise RuntimeError("Ordinary read changed committed clock/camera or left a pending append")
                self.tracking_stats["read_arrivals"] += 1
                self.tracking_stats["ordinary_stage12_skips"] += 1
            if self._paged is not None and self._paged.layers != 17:
                raise RuntimeError("Physical KV cache must keep all B14 retained layers")
            return result
        finally:
            # Restore the construction layout even after rejected input/failure.
            self.skip = set(KEY_SKIP)


def _create_stream(model, **kwargs):
    if model._stream is not None:
        raise RuntimeError("Close the active stream before creating another")
    stream = HybridStream(model, **kwargs)
    model._stream = stream
    return stream


def install(model):
    """Install the fixed hybrid on a loaded model, returning the same model.

    Call after ``load_model(..., compile=True/False, depth=True/False)``.
    Existing native camera/depth configuration is preserved; full-output speed
    comparisons must load ``depth=True``. Public create_stream/online APIs remain
    unchanged. The original B16 matrix is never fitted or modified here.
    """
    if model._stream is not None:
        raise RuntimeError("Cannot install hybrid execution on an active stream")
    if (model.height, model.width) != (288, 512):
        raise ValueError("The fixed hybrid requires native 512x288 geometry")
    if model.config.scale_frames != 8 or model.config.sliding_window != 64:
        raise ValueError("The fixed hybrid requires the eight-frame prefix and 64-keyframe window")
    if model.metadata.get("checkpoint_sha256") != EXPECTED_CHECKPOINT_HASH:
        raise ValueError("The fixed hybrid requires the original LingBot-Map V2 checkpoint")
    key_spec, read_spec = checked_specs()
    # The standard installer owns map loading and creates B14's stable skip set.
    install_variant(model, B14_SPEC)
    extra = torch.load(read_spec["maps"][-1], map_location=model.device, weights_only=True)
    if (len(extra) != 2 or any(x.shape != (1024, 1024) or x.dtype != torch.float32
                             or not torch.isfinite(x).all() for x in extra)):
        raise ValueError("Expected two finite original FP32 stage-12 maps")
    model.pruning_maps[12] = extra
    model.create_stream = MethodType(_create_stream, model)
    description = dict(
        id="b14_key_b16_ordinary_original_stage12",
        method="role_conditional_static_gap", kind="typed",
        key_blocks_removed=14, ordinary_blocks_removed=16,
        key_cuts=KEY_CUTS, ordinary_cuts=READ_CUTS,
        maps=read_spec["maps"], map_sha256=list(EXPECTED_MAP_HASHES),
        key_spec=str(B14_SPEC), key_spec_sha256=sha(B14_SPEC),
        ordinary_spec=str(B16_SPEC), ordinary_spec_sha256=sha(B16_SPEC),
        physical_cache_layout="B14, 17 retained global layers; never renumbered during reads",
        prefix="B14 on all eight initialization frames", precision="unchanged from native/pruned stream",
        source_sha256=sha(Path(__file__)),
    )
    # Clearly distinguish this mixed policy from the standard B14 installer.
    model.metadata["pruning_spec"] = description
    model.metadata["key_restore"] = description
    return model
