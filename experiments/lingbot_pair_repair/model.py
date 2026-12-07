"""Small geometry completion heads sharing the same monocular prior and decoder."""
import torch
from torch import nn
from torch.nn import functional as F


def gather_window(image, ij):
    """Gather per-example ROI grids, ij=[B,H,W] raster indices."""
    b, c = image.shape[:2]
    index = ij.flatten(1).unsqueeze(1).expand(-1, c, -1)
    return image.reshape(b, c, -1).gather(2, index).reshape(b, c, *ij.shape[-2:])


def local_mean(x, width):
    if width == 1:
        return x
    r = width // 2
    x = F.avg_pool2d(x, (1, width), stride=1, padding=(0, r), count_include_pad=False)
    return F.avg_pool2d(x, (width, 1), stride=1, padding=(r, 0), count_include_pad=False)


class RepairNet(nn.Module):
    """Predict a positive depth and a reliability map in a 128x192 current ROI.

    RGB is Bx3x288x512 in [0,1]. Depth and validity refer to the current frame's
    cheap projected geometry. The old-from-current transformation translation
    must be in the units of that depth. Origins are pixel (y,x), divisible by 4.
    """
    def __init__(self, mode):
        super().__init__()
        if mode not in ('single', 'pair'):
            raise ValueError(mode)
        self.mode = mode
        self.register_buffer('inverse_factors', torch.linspace(.55, 1.55, 8))
        yy, xx = torch.meshgrid(torch.arange(32), torch.arange(48), indexing='ij')
        self.register_buffer('yy', yy, persistent=False)
        self.register_buffer('xx', xx, persistent=False)
        self.mono = nn.Sequential(
            nn.Conv2d(8, 20, 3, padding=1), nn.SiLU(),
            nn.Conv2d(20, 20, 3, padding=2, dilation=2), nn.SiLU(),
            nn.Conv2d(20, 16, 3, padding=4, dilation=4), nn.SiLU(),
        )
        self.init_depth = nn.Conv2d(16, 1, 1)
        self.decode = nn.Sequential(
            nn.Conv2d(32, 20, 3, padding=1), nn.SiLU(),
            nn.Conv2d(20, 16, 3, padding=2, dilation=2), nn.SiLU(),
            nn.Conv2d(16, 2, 1),
        )
        nn.init.zeros_(self.init_depth.weight)
        nn.init.zeros_(self.init_depth.bias)
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def cost_volume(self, color, old_image, prior, k, old_k, transform, px, py):
        """Average local photometric residual for eight fronto-parallel hypotheses."""
        b, _, h, w = color.shape
        old_color = F.avg_pool2d(old_image, 4)
        ray_x = (px - k[:, 0, 2, None, None]) / k[:, 0, 0, None, None]
        ray_y = (py - k[:, 1, 2, None, None]) / k[:, 1, 1, None, None]
        rays = torch.stack((ray_x, ray_y, torch.ones_like(px)), 1).flatten(2)
        direction = (transform[:, :3, :3] @ rays).reshape(b, 3, h, w)
        # Translation / depth instead of absolute point coordinates retains scale invariance.
        inv = self.inverse_factors.view(1, 1, -1, 1, 1) / prior.unsqueeze(2)
        q = direction.unsqueeze(2) + transform[:, :3, 3, None, None, None] * inv
        qx, qy, qz = q.unbind(1)
        ox = qx / qz.clamp_min(1e-5) * old_k[:, 0, 0, None, None, None] + old_k[:, 0, 2, None, None, None]
        oy = qy / qz.clamp_min(1e-5) * old_k[:, 1, 1, None, None, None] + old_k[:, 1, 2, None, None, None]
        ih, iw = old_image.shape[-2:]
        valid = (qz > 1e-5) & (ox >= 1.5) & (ox <= iw - 2.5) & (oy >= 1.5) & (oy <= ih - 2.5)
        grid = torch.stack(((ox + .5) * (2 / iw) - 1, (oy + .5) * (2 / ih) - 1), -1)
        warp = F.grid_sample(old_color, grid.reshape(b, 8*h, w, 2), align_corners=False)
        cost = (warp.reshape(b, 3, 8, h, w) - color.unsqueeze(2)).abs().mean(1)
        visibility = local_mean(valid.to(color.dtype), 3)
        cost = local_mean(cost * valid, 3) / visibility.clamp_min(1e-3)
        return torch.cat((cost * 8, visibility), 1)

    def forward(self, rgb, prev_rgb, depth, support, K, prev_K, prev_from_cur, origin):
        b, _, h, w = rgb.shape
        valid = support.bool() & torch.isfinite(depth) & (depth > 0)
        clean = torch.where(valid, depth, 0.)
        # Normalizer is computed from cheap observed geometry only.
        sampled = clean[:, :, 4::8, 4::8].flatten(1)
        sorted_z = sampled.sort().values
        n = (sampled > 0).sum(1, keepdim=True)
        ix = (sampled.shape[1] - 1 - (n-1).clamp_min(0)//2).clamp_min(0)
        scale = sorted_z.gather(1, ix).reshape(b, 1, 1, 1)
        scale = torch.where(scale > 1e-6, scale, torch.ones_like(scale))
        normalized = clean / scale
        valid4 = F.avg_pool2d(valid.to(rgb.dtype), 4)
        depth4 = F.avg_pool2d(normalized, 4)
        # Propagate trustworthy depth into holes using successively larger neighborhoods.
        anchor = torch.ones_like(depth4)
        for width in (17, 7, 3, 1):
            mass = local_mean(valid4, width)
            mean = local_mean(depth4, width) / mass.clamp_min(1e-5)
            anchor = torch.where(mass > .04, mean, anchor)
        y = origin[:, 0, None, None] // 4 + self.yy
        x = origin[:, 1, None, None] // 4 + self.xx
        ij = y * (w // 4) + x
        color = gather_window(F.avg_pool2d(rgb, 4), ij)
        anchor = gather_window(anchor, ij).clamp(.04, 20)
        observed = gather_window(valid4, ij)
        wide_support = gather_window(local_mean(valid4, 9), ij)
        px, py = x.to(rgb.dtype) * 4 + 1.5, y.to(rgb.dtype) * 4 + 1.5
        context = torch.cat((color, anchor.log(), observed, wide_support,
                             px[:, None] / w - .5, py[:, None] / h - .5), 1)
        latent = self.mono(context)
        prior = anchor * scale * torch.exp(self.init_depth(latent).clamp(-2, 2))
        if self.mode == 'pair':
            cost = self.cost_volume(color, prev_rgb, prior, K, prev_K, prev_from_cur, px, py)
        else:
            # Current color context for the identical-width second-stage decoder.
            cost = latent
        residual, logits = self.decode(torch.cat((latent, cost), 1)).chunk(2, dim=1)
        log_z = prior.log() + residual.clamp(-2, 2)
        z = F.interpolate(log_z, scale_factor=4, mode='bilinear', align_corners=False).exp()
        conf = F.interpolate(logits, scale_factor=4, mode='bilinear', align_corners=False).sigmoid()
        return z, conf
