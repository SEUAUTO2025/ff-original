"""Causal datasets for the scene-reader teacher-fidelity pilot.

The cached query teacher outputs are supervision only. Model inputs contain
the current encoder features and strictly earlier committed keyframes.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


def load_scene(path: str | Path) -> dict[str, Any]:
    """Read tensor-only collector output without executing pickle globals."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as exc:
        if "mmap" not in str(exc).lower():
            raise
        return torch.load(path, map_location="cpu", weights_only=True)


def _validate_scene(record: dict[str, Any], path: Path) -> None:
    required = {
        "schema_version", "scene", "split", "query_features", "depth",
        "confidence", "poses", "intrinsics", "key_ids", "key_features", "images",
    }
    missing = required.difference(record)
    if missing:
        raise ValueError(f"{path}: missing fields {sorted(missing)}")
    if record["schema_version"] != 1:
        raise ValueError(f"{path}: unsupported schema version")
    if record["split"] not in {"train", "validation"}:
        raise ValueError(f"{path}: split must be train or validation")
    if not isinstance(record["scene"], str) or not record["scene"]:
        raise ValueError(f"{path}: scene must be a nonempty string")
    depth = record["depth"]
    if depth.ndim != 3:
        raise ValueError(f"{path}: depth must be [T,H,W]")
    n, h, w = depth.shape
    if (h, w) != (288, 512):
        raise ValueError(f"{path}: expected native depth geometry 288x512")
    expected = {
        "query_features": (n, 576, 1024), "confidence": (n, h, w),
        "poses": (n, 4, 4), "intrinsics": (n, 3, 3),
    }
    for name, shape in expected.items():
        if tuple(record[name].shape) != shape:
            raise ValueError(f"{path}: {name} has shape {tuple(record[name].shape)}, expected {shape}")
    ids = record["key_ids"]
    if ids.ndim != 1 or ids.dtype != torch.int64 or not len(ids):
        raise ValueError(f"{path}: key_ids must be nonempty int64 vector")
    if bool((ids < 0).any()) or bool((ids >= n).any()) or bool((ids[1:] <= ids[:-1]).any()):
        raise ValueError(f"{path}: key_ids must be sorted, unique, and in range")
    if tuple(record["key_features"].shape) != (len(ids), 4, 581, 2048):
        raise ValueError(f"{path}: key_features shape does not match four native taps")
    if len(record["images"]) != n:
        raise ValueError(f"{path}: images length does not match frames")
    if not torch.isfinite(record["poses"]).all() or not torch.isfinite(record["intrinsics"]).all():
        raise ValueError(f"{path}: poses and intrinsics must be finite")


class SceneDataset(Dataset):
    """Scene-disjoint, fixed-K, strictly-past keyframe memory samples.

    Duplicate scene IDs, including a train/validation overlap, are rejected.
    If fewer than K earlier keys exist, the earliest available key is repeated
    on the left. No future key and no query teacher target fills the memory.
    The default two-key pilot has eight initialization keys, so padding is
    normally unnecessary.
    """

    def __init__(self, data_dir: str | Path, split: str = "train", memory_keys: int = 2):
        if split not in {"train", "validation"}:
            raise ValueError("split must be train or validation")
        if memory_keys < 1:
            raise ValueError("memory_keys must be positive")
        self.data_dir = Path(data_dir)
        self.split = split
        self.memory_keys = memory_keys
        self.records: list[dict[str, Any]] = []
        self.samples: list[tuple[int, int]] = []
        self._cache: OrderedDict[int, dict[str, Any]] = OrderedDict()
        seen: dict[str, tuple[str, Path]] = {}
        visits: dict[str, tuple[str, Path]] = {}
        files = sorted(self.data_dir.rglob("*.pt"))
        if not files:
            raise ValueError(f"No scene .pt files found in {self.data_dir}")
        for path in files:
            record = load_scene(path)
            _validate_scene(record, path)
            scene, record_split = record["scene"], record["split"]
            if scene in seen:
                other_split, other_path = seen[scene]
                raise ValueError(
                    f"Scene {scene!r} appears more than once ({other_split}: {other_path}; "
                    f"{record_split}: {path}); scene-disjoint splits are required"
                )
            seen[scene] = (record_split, path)
            visit = record.get("metadata", {}).get("visit_id")
            if visit is not None:
                if not isinstance(visit, str) or not visit:
                    raise ValueError(f"{path}: metadata.visit_id must be a nonempty string")
                if visit in visits and visits[visit][0] != record_split:
                    other_split, other_path = visits[visit]
                    raise ValueError(f"Visit {visit!r} crosses splits ({other_split}: {other_path}; {record_split}: {path})")
                visits[visit] = (record_split, path)
            if record_split != split:
                continue
            index = len(self.records)
            key_ids = record["key_ids"].tolist()
            self.records.append({"path": path, "scene": scene, "key_ids": key_ids, "visit_id": visit})
            key_set = set(key_ids)
            for query_id in range(8, len(record["depth"])):
                if query_id not in key_set and any(k < query_id for k in key_ids):
                    self.samples.append((index, query_id))
        if not self.samples:
            raise ValueError(f"No causal non-keyframe samples in split {split!r}")
        self.scenes = [r["scene"] for r in self.records]
        self.scene_first_sample: dict[str, int] = {}
        for sample_index, (record_index, _) in enumerate(self.samples):
            self.scene_first_sample.setdefault(self.records[record_index]["scene"], sample_index)

    def __len__(self) -> int:
        return len(self.samples)

    def _record(self, index: int) -> dict[str, Any]:
        if index not in self._cache:
            self._cache[index] = load_scene(self.records[index]["path"])
            if len(self._cache) > 2:
                self._cache.popitem(last=False)
        self._cache.move_to_end(index)
        return self._cache[index]

    def __getitem__(self, index: int) -> dict[str, Any]:
        record_index, query_id = self.samples[index]
        record = self._record(record_index)
        all_ids = record["key_ids"]
        preceding_positions = torch.nonzero(all_ids < query_id, as_tuple=False).flatten()
        positions = preceding_positions[-self.memory_keys:]
        if len(positions) < self.memory_keys:
            positions = torch.cat((positions[:1].repeat(self.memory_keys - len(positions)), positions))
        memory_ids = all_ids[positions]
        anchor_id = int(memory_ids[-1])
        assert anchor_id < query_id and bool((memory_ids < query_id).all())

        anchor_depth = record["depth"][anchor_id].float()
        valid_anchor = torch.isfinite(anchor_depth) & (anchor_depth > 0)
        if not bool(valid_anchor.any()):
            raise ValueError(f"{record['scene']} key {anchor_id}: no positive finite anchor depth")
        scale = anchor_depth[valid_anchor].median()
        anchor_pose = record["poses"][anchor_id].float()
        anchor_rotation_t = anchor_pose[:3, :3].T
        anchor_translation = anchor_pose[:3, 3]

        # Pixel coordinates denote pixel centers. A 16x16 patch spans 0..15,
        # so its geometric center is 7.5; sample depth at nearest pixel 8.
        ys = torch.arange(18, dtype=torch.float32) * 16 + 7.5
        xs = torch.arange(32, dtype=torch.float32) * 16 + 7.5
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        uv1 = torch.stack((xx, yy, torch.ones_like(xx)), dim=-1).reshape(-1, 3)
        iy, ix = (yy + 0.5).long(), (xx + 0.5).long()
        memory_xyz = torch.zeros(self.memory_keys, 581, 3)
        for slot, key_id in enumerate(memory_ids.tolist()):
            depth = record["depth"][key_id].float()[iy, ix].flatten()
            valid = torch.isfinite(depth) & (depth > 0)
            safe_depth = torch.where(valid, depth, torch.zeros_like(depth))
            intrinsics = record["intrinsics"][key_id].float()
            rays = torch.linalg.solve(intrinsics, uv1.T).T
            local_xyz = rays * safe_depth[:, None]
            pose = record["poses"][key_id].float()
            world_xyz = local_xyz @ pose[:3, :3].T + pose[:3, 3]
            xyz = (world_xyz - anchor_translation) @ anchor_rotation_t.T / scale
            memory_xyz[slot, 5:] = torch.where(valid[:, None], xyz, torch.zeros_like(xyz))

        query_pose = record["poses"][query_id].float()
        target_rotation = anchor_rotation_t @ query_pose[:3, :3]
        target_translation = anchor_rotation_t @ (query_pose[:3, 3] - anchor_translation) / scale
        target_depth = record["depth"][query_id].float()
        target_valid = torch.isfinite(target_depth) & (target_depth > 0)
        target_depth = torch.where(target_valid, target_depth / scale, torch.zeros_like(target_depth))
        intrinsics = record["intrinsics"][query_id].float()
        h, w = target_depth.shape
        target_intrinsics = torch.stack((intrinsics[0, 0] / w, intrinsics[1, 1] / h,
                                         intrinsics[0, 2] / w, intrinsics[1, 2] / h))
        return {
            # Keep the collector's compact CPU dtypes; model projections cast
            # after transfer. Expanding four key taps to CPU FP32 wastes copies.
            "query_features": record["query_features"][query_id],
            "key_features": record["key_features"][positions],
            "memory_xyz": memory_xyz,
            "anchor_depth": torch.where(valid_anchor, anchor_depth / scale, torch.zeros_like(anchor_depth)),
            "target_depth": target_depth, "target_valid": target_valid,
            "target_rotation": target_rotation, "target_translation": target_translation,
            "target_intrinsics": target_intrinsics,
            "scale": scale, "scene": record["scene"], "query_id": query_id,
            "anchor_id": anchor_id, "memory_ids": memory_ids.clone(), "sample_index": index,
        }

    def wrong_history_index(self, scene: str) -> int | None:
        """Deterministically select a memory donor from a different scene."""
        return next((index for name, index in sorted(self.scene_first_sample.items()) if name != scene), None)


def collate_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    from torch.utils.data._utils.collate import default_collate
    return default_collate(samples)


def to_device(batch: dict[str, Any], device: torch.device | str) -> dict[str, Any]:
    return {name: value.to(device) if torch.is_tensor(value) else value for name, value in batch.items()}
