"""Mixed INT8/BF16 weight packing with a BF16 rounding-error guard.

Store the weights that can be represented on an INT8 lattice and keep
exceptions in BF16. Unpack once at load time. Never count this as dense W8.
"""
import torch


def pack(weight):
    x = weight.detach().float().contiguous().flatten()
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite weight")
    # Try power-of-two steps near one standard deviation. The mask distinguishes
    # excluded weights without storing a 32-bit index for each exception.
    center = x.square().mean().sqrt().clamp_min(1e-30).log2().round() - 7
    target = x.bfloat16()
    best = None
    for offset in (-1, 0, 1, 2):
        scale = torch.exp2(center + offset)
        q = (x / scale).round().clamp(-128, 127).to(torch.int8)
        keep = (q * scale).bfloat16() == target
        count = int(keep.sum())
        if best is None or count > best[0]:
            best = count, keep, q, scale
    _, keep, q, scale = best
    shifts = torch.arange(8, device=x.device, dtype=torch.uint8)
    padded = torch.nn.functional.pad(keep, (0, -x.numel() % 8))
    mask = (padded.view(-1, 8).byte() << shifts).sum(1).byte()
    return dict(mask=mask, codes=q[keep], scale=scale, exceptions=target[~keep])


def unpack(packet, shape):
    mask, q, scale, residual = (packet[k] for k in ("mask", "codes", "scale", "exceptions"))
    out = residual.new_empty(residual.numel() + q.numel())
    shifts = torch.arange(8, device=q.device, dtype=torch.uint8)
    keep = ((mask[:, None] >> shifts) & 1).flatten()[:out.numel()].bool()
    out[keep] = (q * scale).bfloat16()
    out[~keep] = residual
    return out.reshape(shape)


@torch.no_grad()
def apply_mixed(layers):
    total = integer = size = 0
    for layer in layers:
        w = layer.weight
        packet = pack(w)
        values = unpack(packet, w.shape)
        if not torch.equal(values, w.bfloat16()):
            raise RuntimeError("Unexpected BF16 weight drift")
        integer += packet["codes"].numel()
        total += w.numel()
        size += sum(t.numel()*t.element_size() for t in packet.values())
        layer.to(dtype=torch.bfloat16 if w.is_cuda else w.dtype)
        layer.weight.copy_(values)
    return dict(int8_elements=integer, bf16_exceptions=total-integer, packed_weight_bytes=size)
