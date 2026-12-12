"""Depth Pro 2 inference PTQ, restricted to the DPT decoder.

The reference path stores dequantized weights. It measures quantization
error with the existing floating-point convolution backend.
"""
import torch
from torch import nn
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


from .quant_common import MODES, fit_codes


def _weight_qdq(conv, bits, group_size):
    # Put input channels last, including for transposed [I, O, H, W] filters.
    transposed = isinstance(conv, nn.ConvTranspose2d)
    w = conv.weight.detach().float()
    w = w.permute(1, 2, 3, 0) if transposed else w.permute(0, 2, 3, 1)
    if group_size:
        rows = w.reshape(-1, w.shape[-1])
        rows = F.pad(rows, (0, -rows.shape[1] % group_size))
        groups = rows.reshape(-1, group_size)
    else:
        groups = w.reshape(w.shape[0], -1)
    q, scale = fit_codes(groups, bits)
    values = q * scale
    if group_size:
        values = values.view_as(rows)[:, :w.shape[-1]]
    w = values.reshape_as(w)
    return (w.permute(3, 0, 1, 2) if transposed else w.permute(0, 3, 1, 2)).contiguous()


if triton is not None:
    @triton.jit
    def _qdq_kernel(X, Y, WIDTH: tl.constexpr, TILE: tl.constexpr,
                    LIMIT: tl.constexpr, CLIP: tl.constexpr):
        # Contiguous groups within one row. Include zero for ReLU and padding.
        pid = tl.program_id(0)
        tiles = tl.cdiv(WIDTH, TILE)
        col = pid % tiles * TILE + tl.arange(0, TILE)
        offset = pid // tiles * WIDTH + col
        x = tl.load(X + offset, col < WIDTH, other=0.).to(tl.float32)
        lo = tl.minimum(tl.min(x, 0), 0.) * CLIP
        hi = tl.maximum(tl.max(x, 0), 0.) * CLIP
        scale = tl.maximum(hi - lo, 1e-12) / LIMIT
        zero = tl.floor(-lo / scale + 0.5)
        q = tl.maximum(0., tl.minimum(LIMIT, tl.floor(x / scale + 0.5) + zero))
        tl.store(Y + offset, (q - zero) * scale, col < WIDTH)

    @triton.jit
    def _pack_pixels(X, Q, S, HW, C: tl.constexpr, NC: tl.constexpr,
                     NHWC: tl.constexpr, LIMIT: tl.constexpr, CLIP: tl.constexpr):
        m, c = tl.program_id(0), tl.arange(0, NC)
        offset = m*C+c if NHWC else (m//HW*C+c)*HW+m%HW
        x = tl.load(X + offset, c < C, other=0.).to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(x), 0)*CLIP, 1e-12) / LIMIT
        q = tl.maximum(-LIMIT, tl.minimum(LIMIT, tl.floor(x/scale + 0.5)))
        tl.store(Q + m*C+c, q.to(tl.int8), c < C)
        tl.store(S + m, scale)

    @triton.jit
    def _int_conv(X, XS, W, WS, B, Y, H, WIDTH, M,
                  C: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        # K=2 is the non-overlapping stride-2 transposed convolution. Each
        # quadrant is a separate 1x1 filter, written directly to its pixels.
        m = tl.program_id(0)*BM + tl.arange(0, BM)
        n = tl.program_id(1)*BN + tl.arange(0, BN)
        phase = tl.program_id(2)
        hw = H*WIDTH
        h, w = m//WIDTH % H, m % WIDTH
        acc = tl.full((BM, BN), 0., tl.float32)
        for t in range(9 if K == 3 else 1):
            if K == 3:
                i, j = h+t//3-1, w+t%3-1
                valid = (m < M) & (i >= 0) & (i < H) & (j >= 0) & (j < WIDTH)
                p = m//hw*hw+i*WIDTH+j
            else:
                valid, p = m < M, m
            f = (t+phase)*N+n
            dot = tl.full((BM, BN), 0, tl.int32)
            for a in range(0, C, BK):
                c = a+tl.arange(0, BK)
                x = tl.load(X + p[:, None]*C+c[None, :], valid[:, None] & (c[None, :] < C), 0)
                wt = tl.load(W + f[None, :]*C+c[:, None], (n[None, :] < N) & (c[:, None] < C), 0)
                dot = tl.dot(x, wt, dot, out_dtype=tl.int32)
            sx = tl.load(XS+p, valid, 0.)
            sw = tl.load(WS+f, n < N, 0.)
            acc += dot.to(tl.float32)*sx[:, None]*sw[None, :]
        if K == 2:
            m = (m//WIDTH*2+phase//2)*WIDTH*2+w*2+phase%2
        if B is not None:
            acc += tl.load(B+n, n < N, 0.)[None, :]
        tl.store(Y + m[:, None]*N+n[None, :], acc,
                 (m[:, None] < M*(4 if K == 2 else 1)) & (n[None, :] < N))


class _IntConv(nn.Module):
    """Symmetric low-bit values packed as int8, with int8 x int8 -> int32 dots."""

    def __init__(self, conv, bits, clip):
        super().__init__()
        self.k, self.bits, self.clip = conv.kernel_size[0], bits, clip
        transposed = isinstance(conv, nn.ConvTranspose2d)
        if (conv.kernel_size != (self.k, self.k) or conv.dilation != (1, 1)
                or (transposed and (self.k != 2 or conv.stride != (2, 2)
                                    or conv.padding != (0, 0) or conv.output_padding != (0, 0)))
                or (not transposed and (self.k not in (1, 3) or conv.stride != (1, 1)
                                        or conv.padding != (self.k//2, self.k//2)))):
            raise ValueError("Expected a DP2 convolution geometry")
        w = conv.weight.detach().float()
        w = w.permute(2, 3, 1, 0) if transposed else w.permute(2, 3, 0, 1)
        q, scale = fit_codes(w.reshape(-1, conv.in_channels), bits)
        self.register_buffer("weight", q.to(torch.int8).contiguous())
        self.register_buffer("scale", scale.contiguous())
        self.register_buffer("bias", None if conv.bias is None else conv.bias.detach().float())
        self.out_channels = conv.out_channels

    def forward(self, x):
        nhwc = x.is_contiguous(memory_format=torch.channels_last)
        if not nhwc:
            x = x.contiguous()
        b, c, h, w = x.shape
        n, m = self.out_channels, b*h*w
        up = 2 if self.k == 2 else 1
        q = torch.empty((m, c), device=x.device, dtype=torch.int8)
        scale = torch.empty((m,), device=x.device, dtype=torch.float32)
        out = torch.empty((b, h*up, w*up, n), device=x.device, dtype=x.dtype)
        with torch.cuda.device(x.device):
            _pack_pixels[(m,)](x, q, scale, h*w, c, triton.next_power_of_2(c),
                               nhwc, 2**(self.bits-1)-1, self.clip, num_warps=1 if c <= 256 else 4)
            grid = (triton.cdiv(m, 64), triton.cdiv(n, 64), up*up)
            _int_conv[grid](q, scale, self.weight, self.scale, self.bias, out,
                            h, w, m, c, n, self.k, 64, 64, 64)
        return out.permute(0, 3, 1, 2)


def _activation_qdq(x, bits, tile, clip):
    # NCHW groups adjacent spatial positions. NHWC groups adjacent channels.
    nhwc = x.is_contiguous(memory_format=torch.channels_last)
    if not nhwc:
        x = x.contiguous()
    width = x.shape[1] if nhwc else x.shape[2] * x.shape[3]
    limit = (1 << bits) - 1
    if triton is not None and x.is_cuda:
        out = torch.empty_like(x)
        grid = (x.numel() // width * triton.cdiv(width, tile),)
        with torch.cuda.device(x.device):
            _qdq_kernel[grid](x, out, width, tile, limit, clip, num_warps=1)
        return out
    rows = (x.permute(0, 2, 3, 1) if nhwc else x).reshape(-1, width)
    padded = F.pad(rows.float(), (0, -width % tile))
    blocks = padded.reshape(-1, tile)
    lo = blocks.amin(1, True).clamp_max(0) * clip
    hi = blocks.amax(1, True).clamp_min(0) * clip
    scale = (hi - lo).clamp_min(1e-12) / limit
    zero = torch.floor(-lo / scale + 0.5)
    codes = (torch.floor(blocks / scale + 0.5) + zero).clamp_(0, limit)
    out = ((codes - zero) * scale).reshape_as(padded)[:, :width].contiguous().to(x.dtype)
    if nhwc:
        return out.view_as(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    return out.view_as(x)


class _InputQDQ(nn.Module):
    def __init__(self, conv, bits, tile, clip):
        super().__init__()
        self.conv, self.bits, self.tile, self.clip = conv, bits, tile, clip

    def forward(self, x):
        return self.conv(_activation_qdq(x, self.bits, self.tile, self.clip))


def _fold_projections(decoder):
    # DPT's upsampling and projection are adjacent linear maps with no activation.
    for block in decoder.fusions:
        up, proj = block.deconv, block.out_conv
        if (not isinstance(up, nn.ConvTranspose2d) or up.bias is not None
                or not isinstance(proj, nn.Conv2d) or proj.kernel_size != (1, 1)
                or proj.stride != (1, 1) or proj.padding != (0, 0)
                or proj.in_channels != proj.out_channels or proj.bias is None):
            raise ValueError("Expected DP2 deconvolution followed by 1x1 projection")
        matrix = proj.weight[:, :, 0, 0].float()
        up.weight.copy_(torch.einsum("oj,ijhw->iohw", matrix, up.weight.float()))
        up.bias = proj.bias
        block.out_conv = nn.Identity()


@torch.no_grad()
def apply_depth(model, mode, backend="reference", *, group_size=64, activation_group=128,
                clip=1.0, fuse=False, graph=False):
    """Transform a freshly loaded DP2 in place. group_size=0 selects per-output scales."""
    mode = mode.lower()
    if mode not in MODES or backend not in ("reference", "int8", "mixed"):
        raise ValueError(f"Unsupported depth quantization: {mode}/{backend}")
    if group_size < 0 or activation_group not in (16, 32, 64, 128, 256, 512, 1024) or not 0 < clip <= 1:
        raise ValueError("Invalid group size or clipping ratio")
    decoder = model.decoder
    if getattr(decoder, "_depth_ptq", False):
        raise ValueError("Reload the original weights before applying depth PTQ again")
    wb, ab = MODES[mode]
    if backend == "int8" and (triton is None or not next(decoder.parameters()).is_cuda or ab == 16):
        raise ValueError("The int8 backend requires CUDA, Triton, and A4/A6/A8")
    if backend == "int8" and (group_size != 64 or activation_group != 128):
        raise ValueError("The INT8 backend uses per-pixel and per-filter-offset scales")
    if fuse:
        _fold_projections(decoder)
    layers = [(name, layer) for name, layer in decoder.named_modules()
              if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d))]
    if not layers or any(layer.groups != 1 for _, layer in layers):
        raise ValueError("Expected a DPT decoder with ungrouped convolutions")
    dtype = torch.bfloat16 if layers[0][1].weight.is_cuda else layers[0][1].weight.dtype
    extra = {}
    if backend == "mixed":
        from .mixed import apply_mixed
        if mode != "w8a16" or group_size != 64 or activation_group != 128 or clip != 1.0:
            raise ValueError("Mixed coding uses one INT8 scale per tensor and BF16 exceptions")
        extra = apply_mixed([conv for _, conv in layers])
    for name, conv in ([] if backend == "mixed" else layers):
        if backend == "int8":
            decoder.set_submodule(name, _IntConv(conv, wb, clip).eval())
            continue
        weight = _weight_qdq(conv, wb, group_size)
        conv.to(dtype=dtype)
        conv.weight.copy_(weight)
        if ab != 16:
            decoder.set_submodule(name, _InputQDQ(conv, ab, activation_group, clip).eval())
    decoder._depth_ptq = True
    meta = dict(scope="decoder", mode=mode, backend=backend, convolutions=len(layers), fuse=fuse,
                weight_elements=sum(m.weight.numel() for _, m in layers),
                clip=clip if ab != 16 else None)
    if graph:
        from .decoder_graph import capture_decoder
        meta["graph"] = capture_decoder(model)
    if backend == "mixed":
        return dict(meta, **extra, weight_storage=str(dtype), kernel="floating_conv")
    if backend == "int8":
        return dict(meta, weight_group="output_and_offset", activation_group="pixel",
                    weight_storage="torch.int8", kernel="triton_int8_dot_int32")
    return dict(meta, weight_group=group_size, activation_group=activation_group if ab != 16 else None,
                weight_storage=str(dtype), kernel="floating_conv")
