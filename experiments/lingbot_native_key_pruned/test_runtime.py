"""CPU routing regression with tiny real transformer blocks and a CPU paged-attention kernel."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

from runtime import NativeKeyPrunedStream, Stream
from lingbot_map2.layers.block import Block


class CpuAttention:
    def __init__(self, workspace, **kwargs):
        pass

    def plan(self, query_ptr, page_ptr, pages, last_length, *args, **kwargs):
        self.pages = pages.long()
        self.last_length = last_length.item()

    def run(self, query, pool):
        pages = pool[self.pages]
        length = (len(pages) - 1) * pages.shape[2] + self.last_length
        keys, values = (bank.flatten(0, 1)[:length].transpose(0, 1).float()
                        for bank in pages.unbind(1))
        return F.scaled_dot_product_attention(query.transpose(0, 1).float(), keys, values).transpose(0, 1)


def tiny_model():
    def embed(images, start):
        tokens = torch.arange(7 * 8).reshape(1, 1, 7, 8) / 32 + images.mean((2, 3, 4))[..., None, None]
        rope = torch.ones(1, 1, images.shape[1], 7, 4, dtype=torch.complex64)
        return tokens, None, rope

    def camera(features, history):
        poses = torch.ones(1, features.shape[1], 9)
        poses[..., :3] = features.mean(dim=-2)[..., :3]
        if history is not None:
            poses[..., :3] += history[:, -1:, :3]
        return poses, poses.clone()

    def depth(features, *, images, **kwargs):
        values = features[-1].mean((-1, -2))[..., None, None].expand(1, -1, 2, 2)
        return values, values.abs()

    cuts = [(1, 1), (5, 10), (12, 12), (14, 14)]
    aggregator = SimpleNamespace(embed=embed, global_blocks=[Block(8, 1) for _ in range(24)],
                                 frame_blocks=[Block(8, 1) for _ in range(24)])
    return SimpleNamespace(
        _native=SimpleNamespace(training=False, aggregator=aggregator, depth_head=depth, camera_head=camera),
        _output_device=torch.device, device=torch.device("cpu"), _compiled=None, _stream=None,
        prepare=lambda frame: frame.reshape(1, 1, 3, 2, 2),
        config=SimpleNamespace(scale_frames=8, max_frames=32, sliding_window=64),
        pruning_skip={i for a, b in cuts for i in range(a, b+1)},
        pruning_maps={b: [torch.eye(8)*1.01, torch.eye(8)*0.99] for _, b in cuts},
    )


def test_native_keys_and_rollback():
    torch.manual_seed(42)
    full = tiny_model()
    read = deepcopy(full)
    full._stream = Stream(full)
    read._stream = NativeKeyPrunedStream(read)
    executed = []
    for i, block in enumerate(read._native.aggregator.frame_blocks):
        block.register_forward_pre_hook(lambda mod, args, i=i: executed.append(i))
    shim = SimpleNamespace(BatchPrefillWithPagedKVCacheWrapper=CpuAttention)
    with patch.dict("sys.modules", {"flashinfer": shim}), full._stream as original, read._stream as hybrid:
        for i in range(16):
            frame = torch.rand(3, 2, 2)
            key = i < 8 or i in {10, 15}
            executed.clear()
            native_output = original.online(frame, persistent=key)
            mixed_output = hybrid.online(frame, persistent=key)
            if i < 7:
                assert native_output is mixed_output is None and not executed
                continue
            assert hybrid._paged.pending is None and hybrid._paged.layers == 24
            assert hybrid.frame_count == original.frame_count == hybrid._paged.count
            assert torch.equal(hybrid._camera, original._camera)
            if key:
                assert executed == list(range(24))
                for field in native_output:
                    torch.testing.assert_close(mixed_output[field], native_output[field], rtol=0, atol=0)
            else:
                assert executed == [i for i in range(24) if i not in read.pruning_skip]
                assert not (native_output["pose_enc"] == mixed_output["pose_enc"]).all()
        assert hybrid.tracking_stats["key_arrivals"] == 10
        assert hybrid.tracking_stats["read_arrivals"] == 6


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_native_keys_and_rollback()
    print("Native keys, B18 reads and transactional state passed on CPU.")
