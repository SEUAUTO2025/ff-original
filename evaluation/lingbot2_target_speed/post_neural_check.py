"""Check the native-weight local signal, identity limits, and public streaming contract on CPU."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from lingbot_map2.layers.dinov3 import build_encoder
from lingbot_map2.utils.load_fn import load_images
from post_neural import HEIGHT, WIDTH, SIZES, NeuralReadout, descriptors, refine, response


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parents[2]
    weights = torch.load(root/'weight/lingbot-map-v2-base-streaming/model_weights.pt', map_location='cpu',
                         weights_only=True, mmap=True)
    weights = weights.get('model', weights)
    with torch.device('meta'):
        encoder = build_encoder(16, 1024)
    encoder.load_state_dict({k.removeprefix('aggregator.patch_embed.'): v for k,v in weights.items()
                             if k.startswith('aggregator.patch_embed.')}, assign=True)
    agg = SimpleNamespace(patch_embed=encoder.eval(),
                          _resnet_mean=torch.tensor([.485,.456,.406]).reshape(1,1,3,1,1),
                          _resnet_std=torch.tensor([.229,.224,.225]).reshape(1,1,3,1,1))
    manifest = json.loads((root/'evaluation/lingbot2_vs_abot_20261130/data/7scenes/office/manifest.json').read_text())
    archive = root/'outputs/lingbot2_target_speed/paired1/fast_region.uniform_384/7scenes/office/depth_samples.npz'
    with np.load(archive) as item:
        frame = load_images([manifest['images'][int(item['ids'][1])]])
        z = F.interpolate(torch.from_numpy(item['depth'][1])[None,None], (HEIGHT,WIDTH), mode='bilinear',
                          align_corners=False)[0,0]
    cpu = torch.device('cpu')
    model = SimpleNamespace(prepare=lambda f:f, device=cpu, _native=SimpleNamespace(aggregator=agg))
    pose = torch.eye(4)[None]
    intr = torch.tensor([[[500.,0,256.],[0,500.,144.],[0,0,1.]]])
    def predict(f, *, persistent):
        return dict(depth=z[None,:,:,None], poses_c2w=pose, intrinsics=intr)
    tiles = torch.tensor([0,47])
    (a,b),_,_ = descriptors(agg, frame.reshape(1,3,HEIGHT,WIDTH), (HEIGHT,WIDTH), tiles, rgb_only=False)
    assert torch.equal(a,b)
    assert torch.count_nonzero(response(a,a,torch.rand(2,8,10))) == 0
    metrics = {}
    for budget in (2,5):
        for route, rgb_only in [('fixed',False),('memory',False),('shift',False),('memory',True)]:
            stream = SimpleNamespace(online=predict)
            reader = NeuralReadout(stream,model,route,budget,rgb_only,SIZES[384])
            key = reader.online(frame,persistent=True)
            result = reader.online(frame,persistent=False)
            out = result['depth'][0,:,:,0]
            assert key['depth'].data_ptr()==z.data_ptr() and stream.coarse_depth_read.data_ptr()==z.data_ptr()
            assert result['poses_c2w'] is pose and result['intrinsics'] is intr
            ids = stream.selected
            mask = torch.zeros((6,8),dtype=torch.bool)
            mask[ids//8,ids%8] = True
            mask = mask.repeat_interleave(48,0).repeat_interleave(64,1)
            assert torch.equal(out[~mask],z[~mask]) and torch.isfinite(out).all()
            relative = (out[mask]/z[mask]-1).abs()
            assert relative.max()>0
            metrics[f'{route}_{budget}_{"rgb" if rgb_only else "dino"}'] = dict(
                selected=ids.tolist(), maximum_fractional_change=float(relative.max()),
                mean_fractional_change=float(relative.mean()),outside_exact=True)
    print(json.dumps({'fixture':'Office RGB and coarse depth reconstructed from archived 36x64 samples; CPU implementation audit only',
                      'identity_scale_and_zero_delta':True,'frozen_blocks':1,'routes':metrics},indent=2))


if __name__=='__main__':
    main()
