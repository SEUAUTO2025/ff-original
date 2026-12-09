"""Inference-only spatial caches and block compilation, matching the streaming baseline."""
import torch


def _period_key(module):
    p = module.periods
    return (p.device, p.dtype, p.data_ptr(), p._version)


def cache_dp2_rope(module):
    original = module.get_embed
    key = value = None

    def get_embed(shape=None, dtype=None):
        nonlocal key, value
        if module.training or torch.is_grad_enabled() or torch.is_inference(module.periods):
            return original(shape=shape, dtype=dtype)
        current = (tuple(shape) if shape is not None else None,
                   tuple(module.feat_shape) if module.feat_shape is not None else None,
                   dtype, _period_key(module), module.normalize_coords,
                   module.grid_offset, module.grid_indexing)
        if current != key:
            value = original(shape=shape, dtype=dtype)
            key = current
        return value

    module.get_embed = get_embed


def cache_vggt_rope(module):
    original = module.forward
    key = value = None

    def forward(H, W):
        nonlocal key, value
        if module.training or torch.is_grad_enabled() or torch.is_inference(module.periods):
            return original(H, W)
        current = (H, W, _period_key(module))
        if current != key:
            value = original(H, W)
            key = current
        return value

    module.forward = forward


def optimise_dp2(model, options):
    if options.get('cache_positions', False):
        cache_dp2_rope(model.encoder.rope)
    if options.get('compile', False):
        for block in model.encoder.blocks:
            block.forward = torch.compile(block.forward, mode=options.get('compile_mode', 'reduce-overhead'))


def optimise_vggt(model, options):
    if options.get('cache_positions', False):
        cache_vggt_rope(model.encoder.rope_embed)
        cache_vggt_rope(model.rope)
    if options.get('compile', False):
        for block in [*model.encoder.blocks, model.frame_block, model.global_block]:
            block.forward = torch.compile(block.forward, mode=options.get('compile_mode', 'reduce-overhead'))
