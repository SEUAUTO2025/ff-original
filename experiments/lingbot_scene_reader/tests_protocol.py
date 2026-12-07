"""CPU protocol checks: chronology, coordinate frames, and target isolation.

These checks test cached teacher-fidelity supervision. They do not establish
GT reconstruction accuracy, native CUDA cache parity, or end-to-end speed.
"""
from pathlib import Path
import collections
import copy
import importlib.util
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import SceneDataset


def _scene(name="synthetic", split="train"):
    frames, height, width = 12, 288, 512
    key_ids = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 10])
    poses = torch.eye(4).repeat(frames, 1, 1)
    # Anchor camera is turned 90 degrees around world Z and translated.
    poses[7, :3, :3] = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    poses[7, :3, 3] = torch.tensor([2., 3., 4.])
    # A known current-camera -> anchor-camera transform: Rx(90), [1,2,3].
    relative = torch.eye(4)
    relative[:3, :3] = torch.tensor([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
    relative[:3, 3] = torch.tensor([1., 2., 3.])
    poses[8] = poses[7] @ relative
    intrinsics = torch.tensor([[128., 0., 255.5], [0., 144., 143.5], [0., 0., 1.]]).repeat(frames, 1, 1)
    return dict(
        schema_version=1, scene=name, split=split,
        metadata={"visit_id": name, "source": "synthetic test"},
        query_features=torch.arange(frames, dtype=torch.bfloat16)[:, None, None].expand(frames, 576, 1024),
        depth=torch.full((frames, 1, 1), 4., dtype=torch.float16).expand(frames, height, width),
        confidence=torch.full((1, 1, 1), 2., dtype=torch.float16).expand(frames, height, width),
        poses=poses, intrinsics=intrinsics, key_ids=key_ids,
        key_features=key_ids.to(torch.float16)[:, None, None, None].expand(len(key_ids), 4, 581, 2048),
        images=[f"synthetic/{i:06d}.png" for i in range(frames)],
    )


def _save(folder, record):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{record['scene']}.pt"
    torch.save(record, path)
    return path


def _sample(dataset, query_id=8):
    for i in range(len(dataset)):
        sample = dataset[i]
        if int(sample["query_id"]) == query_id:
            return sample
    raise AssertionError(f"query {query_id} missing")


def test_only_ordinary_frames_and_strictly_past_memory(tmp_path):
    _save(tmp_path, _scene())
    dataset = SceneDataset(tmp_path, split="train", memory_keys=2)
    samples = [dataset[i] for i in range(len(dataset))]
    assert {int(s["query_id"]) for s in samples} == {8, 9, 11}
    for sample in samples:
        query = int(sample["query_id"])
        assert bool((sample["memory_ids"] < query).all())
        expected_anchor = 7 if query < 10 else 10
        assert int(sample["anchor_id"]) == expected_anchor
        assert int(sample["memory_ids"].max()) == expected_anchor


def test_current_and_future_targets_cannot_change_model_inputs(tmp_path):
    record = _scene()
    _save(tmp_path / "original", record)
    original = _sample(SceneDataset(tmp_path / "original", split="train", memory_keys=2))
    changed = dict(record)
    for name in ("depth", "confidence", "poses", "intrinsics"):
        changed[name] = record[name].clone()
    changed["depth"][8:] *= 13
    changed["confidence"][8:] = 0
    changed["poses"][8:, :3, 3] += 123
    changed["intrinsics"][8:, :2] *= 2
    # Change every future keyframe's cached feature, but not any past key.
    key_values = record["key_ids"].to(torch.float16).clone()
    key_values[record["key_ids"] >= 8] += 100
    changed["key_features"] = key_values[:, None, None, None].expand(-1, 4, 581, 2048)
    _save(tmp_path / "changed", changed)
    new = _sample(SceneDataset(tmp_path / "changed", split="train", memory_keys=2))
    for name in ("query_features", "key_features", "memory_xyz", "anchor_depth", "scale", "memory_ids"):
        torch.testing.assert_close(torch.as_tensor(original[name]), torch.as_tensor(new[name]), rtol=0, atol=0)
    assert not torch.equal(original["target_depth"], new["target_depth"])
    assert not torch.equal(original["target_translation"], new["target_translation"])


def test_relative_pose_uses_inverse_anchor_c2w_times_query_c2w(tmp_path):
    _save(tmp_path, _scene())
    sample = _sample(SceneDataset(tmp_path, split="train", memory_keys=2))
    expected_rotation = torch.tensor([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
    torch.testing.assert_close(sample["target_rotation"].float(), expected_rotation)
    torch.testing.assert_close(sample["target_translation"].float(), torch.tensor([.25, .5, .75]))
    torch.testing.assert_close(torch.as_tensor(sample["scale"]).float(), torch.tensor(4.))
    torch.testing.assert_close(sample["target_intrinsics"].float(), torch.tensor([128/512, 144/288, 255.5/512, 143.5/288]))


def test_patch_geometry_and_special_tokens_share_anchor_coordinates(tmp_path):
    _save(tmp_path, _scene())
    sample = _sample(SceneDataset(tmp_path, split="train", memory_keys=2))
    xyz = sample["memory_xyz"].float()
    assert xyz.shape == (2, 581, 3)
    torch.testing.assert_close(xyz[:, :5], torch.zeros_like(xyz[:, :5]), rtol=0, atol=0)
    anchor_position = (sample["memory_ids"] == 7).nonzero().flatten()[-1]
    # Depth / anchor scale is one. The first patch has center (7.5,7.5).
    expected = torch.tensor([(7.5-255.5)/128, (7.5-143.5)/144, 1.])
    torch.testing.assert_close(xyz[anchor_position, 5], expected)
    # Frame six is the identity world pose. Inverse anchor maps [x,y,z]
    # to [y-3, -(x-2), z-4], then divides each coordinate by four.
    previous_position = (sample["memory_ids"] == 6).nonzero().flatten()[-1]
    world_x = 4 * (7.5-255.5)/128
    world_y = 4 * (7.5-143.5)/144
    expected_previous = torch.tensor([(world_y-3)/4, -(world_x-2)/4, 0.])
    torch.testing.assert_close(xyz[previous_position, 5], expected_previous)


def test_invalid_anchor_depth_is_rejected_without_query_fallback(tmp_path):
    record = _scene()
    record["depth"] = record["depth"].clone()
    record["depth"][7] = float("nan")
    _save(tmp_path, record)
    with pytest.raises(ValueError):
        _sample(SceneDataset(tmp_path, split="train", memory_keys=2))


def test_same_scene_cannot_occur_in_training_and_validation(tmp_path):
    _save(tmp_path / "train", _scene())
    _save(tmp_path / "validation", _scene(split="validation"))
    with pytest.raises(ValueError):
        SceneDataset(tmp_path, split="train", memory_keys=2)


def test_native_cache_transient_write_preserves_live_state_and_next_commit():
    """Exercise native transaction code on CPU; FlashInfer math is not tested.

    Free pages and uncommitted special slots intentionally may change after a
    read-only frame. Only logically committed storage is part of the invariant.
    Native Camera state and full teacher outputs require the GPU parity probe.
    """
    source = Path(__file__).resolve().parents[2] / "baseline/lingbot-map-v2/lingbot_map2/layers/flashinfer_cache.py"
    spec = importlib.util.spec_from_file_location("reader_test_native_cache", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class PlanOnly:
        def plan(self, *args, **kwargs):
            pass

    pool = module.PagedKVCache.__new__(module.PagedKVCache)
    pool.layers, pool.heads, pool.dim = 2, 1, 2
    pool.patches, pool.special, pool.scale, pool.window = 4, 1, 2, 2
    pool.capacity, pool.patch_pages, pool.special_pages = 16, 5, 5
    pool.device, pool.dtype, pool.offload_kv = torch.device("cpu"), torch.float32, False
    pool.pool = [torch.zeros(10, 2, 4, 1, 2) for _ in range(2)]
    pool.active, pool.free = collections.deque(), list(range(4, -1, -1))
    pool.count, pool.pending, pool.wrapper = 0, None, PlanOnly()

    def append(cache, value, commit=True):
        cache.begin()
        for layer in range(cache.layers):
            k = torch.full((5, 1, 2), float(value + layer))
            cache.write(layer, k, k + .25)
        cache.commit() if commit else cache.rollback()

    def visible(cache):
        pages = [p for _, p in cache.active]
        live = []
        for bank in cache.pool:
            live.append(bank[pages].clone())
            specials = bank[cache.patch_pages:].permute(0, 2, 1, 3, 4).reshape(-1, 2, 1, 2)
            live.append(specials[:cache.count * cache.special].clone())
        return (cache.count, list(cache.active), list(cache.free)), live

    append(pool, 1)
    append(pool, 2)
    control = copy.deepcopy(pool)
    before_meta, before_values = visible(pool)
    append(pool, 999, commit=False)
    after_meta, after_values = visible(pool)
    assert before_meta == after_meta
    assert pool.pending is None
    for before, after in zip(before_values, after_values):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
    append(pool, 3)
    append(control, 3)
    actual_meta, actual_values = visible(pool)
    expected_meta, expected_values = visible(control)
    assert actual_meta == expected_meta
    for actual, expected in zip(actual_values, expected_values):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
