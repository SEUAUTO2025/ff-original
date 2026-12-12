"""Single-stream CUDA Graph for VGGT-mu 1.1.1's recurrent decoder."""
import inspect

import torch


def capture_pose(model):
    """Install after PTQ and optimise_vggt before first inference. Return counters.

    The encoder, conditioning, and prediction heads stay outside the graph.
    Only one input geometry is retained. The graph is rebuilt on shape changes.
    Run each configuration in its own process to keep Dynamo shape history fixed.
    """
    if model.training or not model.camera_token.is_cuda or model.cfg.steps != 12:
        raise ValueError("Pose graph requires a CUDA eval model with 12 inference steps")
    if hasattr(model, "pose_graph_stats"):
        raise ValueError("Pose graph already installed")
    for block in (model.frame_block, model.global_block):
        # reduce-overhead enables a graph per block. Keep Inductor kernels but
        # let the outer loop own capture, avoiding nested graph replay.
        block.forward = torch.compile(inspect.unwrap(block.forward),
                                      options={"triton.cudagraphs": False})
    original = model.trunk
    stats = model.pose_graph_stats = {"captures": 0, "replays": 0, "fallbacks": 0}
    cached_key = replay = None

    def build(x, batch, views, height, width):
        static = x.clone()
        rope = model.rope(height // 16, width // 16)
        positions = torch.linspace(0, 1, 12).tolist() + [1.0]
        times = [x.new_tensor([[a, b]]) for a, b in zip(positions, positions[1:])]
        count = model.cfg.num_feature_layers
        keep = [round((j + 1) / count * 11) for j in range(count)]
        points, channels = x.shape[1:]

        def loop():
            value = static
            features = []
            for i, t in enumerate(times):
                frame = model.frame_block(value, t, rope)
                g = frame.reshape(batch, views * points, channels)
                value = model.global_block(g, t).reshape_as(static)
                if i in keep:
                    features.append(torch.cat([frame, value], dim=-1).reshape(
                        batch, views, points, 2 * channels))
            return features

        current = torch.cuda.current_stream(x.device)
        side = torch.cuda.Stream(device=x.device)
        side.wait_stream(current)
        with torch.cuda.stream(side):
            for _ in range(3):
                loop()
        current.wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            outputs = loop()
        stats["captures"] += 1

        # Keep GPU constants alive even if the RoPE cache is refreshed.
        def run(value, _constants=(times, rope)):
            static.copy_(value)
            graph.replay()
            stats["replays"] += 1
            return [feat.clone() for feat in outputs]
        return run

    def trunk(images, cond_embed, steps, tokens=None, kv=None):
        nonlocal cached_key, replay
        if (steps != 12 or kv is not None or model.training or not torch.is_inference_mode_enabled()
                or not images.is_cuda or not torch.is_autocast_enabled("cuda")
                or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()):
            stats["fallbacks"] += 1
            return original(images, cond_embed, steps, tokens, kv)
        b, n, _, h, w = images.shape
        encoded = model.encode(images) if tokens is None else tokens
        special = torch.cat([model.camera_token, model.register_token], dim=2)
        special = torch.cat([special[:, :1], special[:, 1:].expand(-1, n - 1, -1, -1)],
                            dim=1).expand(b, -1, -1, -1)
        x = torch.cat([special.flatten(0, 1), encoded.flatten(0, 1)], dim=1)
        x = x + cond_embed.flatten(0, 1)[:, None]
        key = (b, n, h, w, x.device, x.dtype, torch.get_autocast_dtype("cuda"),
               torch.cuda.current_stream(x.device).cuda_stream)
        if key != cached_key:
            with torch.cuda.device(x.device), torch.autocast(
                    "cuda", dtype=torch.get_autocast_dtype("cuda"), cache_enabled=False):
                replay = build(x, b, n, h, w)
            cached_key = key
        return replay(x)

    model.trunk = trunk
    return stats
