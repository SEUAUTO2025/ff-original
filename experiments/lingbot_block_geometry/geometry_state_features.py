"""Label-free summaries of one native block. Patch layout is the canonical 18 by 32 image grid."""
import torch

fields = ['patch_rel_rms', 'cam_rel_rms', 'all_rel_rms', 'pre_spatial',
          'pre_spatial_shuffled', 'pre_neighbor', 'pre_patch_rms',
          'update_common_fraction', 'update_spatial']
_permutations = {}


def _spatial_fraction(centered):
    tile_means = centered.reshape(3, 6, 4, 8, -1).mean(dim=(1, 3))
    return tile_means.square().mean() / centered.square().mean().clamp_min(1e-16)


@torch.no_grad()
def observe(block, x, y):
    """Return an on-device vector, given naturally ordered matching 581-token input and output."""
    a = x.reshape(-1, x.shape[-1]).float()
    b = y.reshape(-1, y.shape[-1]).float()
    if a.shape != b.shape or a.shape[0] != 581:
        raise ValueError(f'Expected one native frame with 581 tokens at physical block {block}')
    d = b - a
    p, dp = a[5:], d[5:]
    coset = p - p.mean(dim=0)
    image = p.reshape(18, 32, -1)
    neighbor = .5 * ((image[1:] - image[:-1]).square().mean() +
                      (image[:,1:] - image[:,:-1]).square().mean())
    if a.device not in _permutations:
        gen = torch.Generator(device='cpu').manual_seed(9014407)
        _permutations[a.device] = torch.randperm(576, generator=gen).to(a.device)
    squared = lambda t: t.square().mean()
    ratio_rms = lambda t, ref: (squared(t)/squared(ref).clamp_min(1e-16)).sqrt()
    return torch.stack([ratio_rms(dp,p), ratio_rms(d[:1],a[:1]), ratio_rms(d,a),
        _spatial_fraction(coset), _spatial_fraction(coset[_permutations[a.device]]),
        neighbor / (2*squared(coset)).clamp_min(1e-16), squared(p).sqrt(),
        squared(dp.mean(dim=0))/squared(dp).clamp_min(1e-16),
        _spatial_fraction(dp-dp.mean(dim=0))])
