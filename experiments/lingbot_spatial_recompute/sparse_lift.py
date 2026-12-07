"""Transport uniformly sampled stage errors to every native patch at its true spatial coordinates."""
from functools import lru_cache
import torch
import torch.nn.functional as F


@lru_cache(maxsize=24)
def grid_parameters(height, width, denominator, device):
    step_y, step_x = 2, denominator // 2
    rows, cols = height // step_y, width // step_x
    # The canonical pgrid samples row 1 and column floor((step_x-1)/2)
    # inside each stratum. Map native patch locations into this coarse grid.
    y = (torch.arange(height, device=device).float() - 1) / step_y
    x = (torch.arange(width, device=device).float() - (step_x-1)//2) / step_x
    y, x = torch.meshgrid(2*y/(rows-1)-1, 2*x/(cols-1)-1, indexing="ij")
    grid = torch.stack((x, y), dim=-1)[None]
    gen = torch.Generator().manual_seed(23317)
    cycle = torch.randperm(rows*cols, generator=gen)
    perm = torch.empty_like(cycle)
    perm[cycle] = cycle.roll(1)
    return grid, torch.arange(rows*cols, device=device), perm.to(device)


def local_field(delta, height, width, mode):
    """Interpolate one measurement per cell, assigned to the canonical site inside that cell."""
    channel_count = delta.shape[-1]
    denominator = height * width // delta.shape[2]
    step_y, step_x = 2, denominator // 2
    rows, cols = height // step_y, width // step_x
    grid, order, permutation = grid_parameters(height, width, denominator, delta.device)
    if mode in ("bilinear", "shufflebilinear"):
        # Preserve the exact marginal channel distribution and observed patches.
        # Only the spatial assignment of the field used on unobserved patches changes.
        delta = delta.index_select(2, permutation if mode == "shufflebilinear" else order)
    field = delta.view(1, rows, cols, channel_count).permute(0, 3, 1, 2)
    if mode == "cell":
        field = field.repeat_interleave(step_y, 2).repeat_interleave(step_x, 3)
    elif mode in ("bilinear", "shufflebilinear"):
        field = F.grid_sample(field.float(), grid, mode="bilinear", padding_mode="border", align_corners=True)
    else:
        raise ValueError(mode)
    return field.permute(0, 2, 3, 1).reshape(1, 1, height*width, channel_count)


@lru_cache(maxsize=16)
def neighborhoods(height, width, denominator, device):
    """Nine real sample sites per target; out-of-image neighbours carry no mass."""
    cell_h, cell_w = 2, denominator//2
    rows, cols = height//cell_h, width//cell_w
    ids = torch.arange(height*width, device=device)
    y, x = ids//width, ids%width
    dy, dx = torch.meshgrid(torch.arange(-1,2,device=device), torch.arange(-1,2,device=device), indexing="ij")
    yy, xx = y[:,None]//cell_h + dy.reshape(1,-1), x[:,None]//cell_w + dx.reshape(1,-1)
    mask = (yy>=0)&(xx>=0)&(yy<rows)&(xx<cols)
    sites = (yy*cols + xx).clamp(0,rows*cols-1)
    sampled_y, sampled_x = yy*cell_h+1, xx*cell_w+(cell_w-1)//2
    distance = ((sampled_y-y[:,None])/cell_h).square() + ((sampled_x-x[:,None])/cell_w).square()
    log_prior = (-.5*distance).masked_fill(~mask,-float("inf"))
    return sites, mask, log_prior


def guided_field(delta, height, width, guide, rows, mode):
    # Guide consists only of the current stage-entry patch state. No target
    # hidden from this stage contributes to matching a source with a query.
    denominator = height*width//delta.shape[2]
    sites, valid, prior = neighborhoods(height, width, denominator, delta.device)
    features = guide[0, 0, 5:, ::16].float()
    if features.shape != (height*width, 64):
        raise ValueError("Guidance expects 64 sampled entry channels per native patch")
    if mode == "shuffleguide":
        features = features.view(height,width,64).roll((height//2,width//2),(0,1)).reshape(-1,64)
    elif mode not in ("guided","spatial3"):
        raise ValueError(mode)
    features = F.normalize(features-features.mean(0), dim=1)
    neighbors = features.index_select(0,rows)[sites]
    cosine = torch.einsum("nc,nkc->nk", features, neighbors)
    count = valid.sum(1,keepdim=True)
    avg = (cosine * valid).sum(1,keepdim=True)/count
    centered = cosine-avg
    deviation = (centered.square()*valid).sum(1,keepdim=True).div(count).sqrt()
    standardized = centered/deviation.clamp_min(1.e-4)
    # A one-standard-deviation similarity difference changes the log-weight
    # by one. This local scale is computed from this frame, without a fit.
    logits = prior + (standardized if mode!="spatial3" else standardized*0)
    weights = logits.softmax(1)
    values = delta[0,0][sites].float()
    return torch.einsum("nm,nmc->nc",weights,values)[None,None]
