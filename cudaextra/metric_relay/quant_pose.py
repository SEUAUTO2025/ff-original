"""Inference-only PTQ for the shared frame and global blocks of VGGT-mu."""
import torch
from torch import nn


from .quant_common import MODES, fit_codes


def _quant_weight(weight, bits, group_size):
    """Symmetric per-row or per-group codes with offline least-squares scales."""
    x = weight.detach().float().reshape(-1, group_size or weight.size(-1))
    q, scale = fit_codes(x, bits)
    return q.to(torch.int8), scale


class _ActivationQDQ(nn.Module):
    """Each token uses its own dynamic scale per group of channels."""
    def __init__(self, linear, bits, group_size):
        super().__init__()
        self.linear = linear
        self.limit = (1 << (bits - 1)) - 1
        self.group_size = group_size or linear.in_features

    def forward(self, x):
        groups = x.float().reshape(-1, self.group_size)
        scale = groups.abs().amax(-1, keepdim=True).clamp_min(1e-12) / self.limit
        q = (groups / scale).round().clamp(-self.limit, self.limit)
        return self.linear((q * scale).reshape_as(x).to(x.dtype))


class _IntegerLinear(nn.Module):
    """Dynamic per-token INT8 x INT8 -> INT32, with optional narrower codes."""
    def __init__(self, linear, codes, scale, bits, dtype):
        super().__init__()
        self.register_buffer("weight", codes)
        self.register_buffer("weight_scale", scale.T.contiguous())
        bias = linear.bias.detach() if linear.bias is not None else None
        if hasattr(linear, "bias_mask"):
            bias = bias * linear.bias_mask
        self.register_buffer("bias", bias)
        self.limit = (1 << (bits - 1)) - 1
        self.out_dtype = dtype

    def forward(self, x):
        rows = x.reshape(-1, self.weight.shape[1]).float()
        scale = rows.abs().amax(1, keepdim=True).clamp_min(1e-12) / self.limit
        q = (rows / scale).round().clamp(-self.limit, self.limit).to(torch.int8)
        output = torch._int_mm(q, self.weight.T).float() * scale * self.weight_scale
        if self.bias is not None:
            output = output + self.bias
        return output.to(self.out_dtype).view(*x.shape[:-1], self.weight.shape[0])


class _GateTable(nn.Module):
    """Pre-evaluated gates for the fixed inference loop only."""
    def __init__(self, gate, steps, dtype):
        super().__init__()
        device = next(gate.parameters()).device
        times = torch.linspace(0, 1, steps).tolist() + [1.0]
        with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
            values = [gate(torch.tensor([[a, b]], device=device)) for a, b in zip(times, times[1:])]
        self.register_buffer("values", torch.cat(values))

    def forward(self, t):
        idx = (t[..., 0] * (len(self.values) - 1)).round().long()
        return self.values[idx]


def _fixed_steps(model, args, kwargs):
    steps = args[2] if len(args) > 2 else kwargs.get("steps")
    if steps is not None and steps != model.cfg.steps:
        raise ValueError("Cached VGGT-mu gates require the configured inference step count")


@torch.no_grad()
def apply_pose(model, mode, backend="reference", *, group_size=None, activation_group=None,
               mlp_only=False, cache_gates=False):
    """Quantize the two recurrent decoder blocks in place before compiling them.

    The reference backend dequantizes weights once, retaining the upstream
    LinearKMaskedBias and floating-point kernels. Group size 0 means one scale
    per output channel (weights) or per token (activations). The int8 backend
    requires group size 0. Its 4- and 6-bit codes use INT8 storage and compute.
    """
    mode = mode.lower()
    if mode not in MODES or backend not in ("reference", "int8", "mixed"):
        raise ValueError(f"Unsupported pose quantization: {mode}/{backend}")
    if getattr(model, "_pose_ptq", False):
        raise ValueError("Reload the original weights before applying pose PTQ again")
    wb, ab = MODES[mode]
    default_group = 0 if backend == "int8" else 64
    group_size = default_group if group_size is None else group_size
    activation_group = default_group if activation_group is None else activation_group
    if backend == "int8" and (ab == 16 or group_size or activation_group):
        raise ValueError("INT8 matmul requires A4/A6/A8 and ungrouped row/token scales")
    names = ("mlp.fc1", "mlp.fc2")
    if not mlp_only:
        names += ("attn.qkv", "attn.proj")
    layers = {f"{block}.{name}": getattr(model, block).get_submodule(name)
              for block in ("frame_block", "global_block") for name in names}
    for layer in layers.values():
        if not isinstance(layer, nn.Linear):
            raise ValueError("Expected VGGT-mu linear projections")
        for g in (group_size, activation_group):
            if g < 0 or (g and layer.in_features % g):
                raise ValueError(f"Group size {g} must divide {layer.in_features}")
    first = next(iter(layers.values())).weight
    dtype = first.dtype
    if first.is_cuda:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    extra = {}
    if backend == "mixed":
        from .mixed import apply_mixed
        if mode != "w8a16" or group_size != 64 or activation_group != 64:
            raise ValueError("Mixed coding uses one INT8 scale per tensor and BF16 exceptions")
        extra = apply_mixed(layers.values())
    for name, layer in (() if backend == "mixed" else layers.items()):
        codes, scale = _quant_weight(layer.weight, wb, group_size)
        if backend == "int8":
            model.set_submodule(name, _IntegerLinear(layer, codes, scale, ab, dtype).eval())
            continue
        layer.to(dtype=dtype)
        layer.weight.copy_((codes * scale).reshape_as(layer.weight))
        if ab < 16:
            model.set_submodule(name, _ActivationQDQ(layer, ab, activation_group).eval())
    if cache_gates:
        for block in (model.frame_block, model.global_block):
            block.depth_scale = _GateTable(block.depth_scale, model.cfg.steps, dtype).eval()
        model.register_forward_pre_hook(_fixed_steps, with_kwargs=True)
    model._pose_ptq = True
    return dict(scope="frame_block+global_block", mode=mode, backend=backend,
                projections=list(layers), weight_elements=sum(m.weight.numel() for m in layers.values()),
                weight_group="tensor" if backend == "mixed" else group_size, **extra,
                activation_group=activation_group if ab < 16 else None,
                cache_gates=cache_gates,
                weight_storage=str(torch.int8 if backend == "int8" else dtype),
                kernel="torch._int_mm" if backend == "int8" else "floating_linear")
