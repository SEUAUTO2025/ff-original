"""Optional CUDA graph for a fixed, inference-only Depth Pro 2 decoder."""
import torch


def capture_decoder(model):
    """Install after quantization and device placement. Return live replay counts.

    Captures just DPT on its first CUDA inference. The caller must keep the
    decoder and weights in place for the lifetime of this inference model.
    Different shapes, layouts, streams and autocast settings run eagerly.
    """
    decoder = model.decoder
    if hasattr(decoder, "_graph_counts"):
        return decoder._graph_counts
    original = decoder.forward
    counts = dict(captures=0, replays=0, fallbacks=0)
    graph = key = inputs = output = None

    def eager(encodings):
        counts["fallbacks"] += 1
        return original(encodings)

    def forward(encodings):
        nonlocal graph, key, inputs, output
        if (decoder.training or not torch.is_inference_mode_enabled()
                or torch.compiler.is_compiling() or not encodings[0].is_cuda):
            return eager(encodings)
        device = encodings[0].device
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                return eager(encodings)
            owner = torch.cuda.current_stream()
            amp = torch.is_autocast_enabled("cuda")
            dtype = torch.get_autocast_dtype("cuda")
            signature = (owner, amp, dtype, tuple(
                (x.device, x.dtype, x.shape, x.stride()) for x in encodings))
            if graph is None:
                if any(x.device != device or not (x.is_contiguous() or
                       x.is_contiguous(memory_format=torch.channels_last)) for x in encodings):
                    return eager(encodings)
                inputs = [torch.empty_strided(x.shape, x.stride(), device=device,
                                             dtype=x.dtype).copy_(x) for x in encodings]
                side = torch.cuda.Stream(device=device)
                side.wait_stream(owner)
                # Never retain borrowed casts from the outer autocast cache.
                with torch.autocast("cuda", enabled=amp, dtype=dtype, cache_enabled=False):
                    with torch.cuda.stream(side):
                        for _ in range(3):
                            original(inputs)
                    owner.wait_stream(side)
                    captured = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(captured, stream=side):
                        output = original(inputs)
                graph, key = captured, signature
                counts["captures"] += 1
            elif signature != key:
                return eager(encodings)
            else:
                for dst, src in zip(inputs, encodings):
                    dst.copy_(src)
            graph.replay()
            counts["replays"] += 1
            # A returned depth feature may outlive the next replay.
            return output.clone()

    decoder.forward = forward
    decoder._graph_counts = counts
    return counts
