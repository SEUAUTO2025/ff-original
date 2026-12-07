"""Measure cross-resolution residual transfer on real held-out images, independently of pose heads."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from anchor_grid import FeatureTransport, pool_features
from grid import SIZES
from lingbot_map2.layers.dinov3 import build_encoder
from lingbot_map2.utils.load_fn import load_images


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--width', type=int, default=320)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    low_hw = SIZES[args.width]
    small = tuple(n // 16 for n in low_hw)
    torch.set_num_threads(2)
    encoder = build_encoder(16, 1024).eval()
    weights = torch.load(root/'weight/lingbot-map-v2-base-streaming/model_weights.pt',
                         mmap=True, weights_only=True, map_location='cpu')
    prefix = 'aggregator.patch_embed.'
    encoder.load_state_dict({k[len(prefix):]: v for k, v in weights.get('model', weights).items()
                             if k.startswith(prefix)}, strict=True, assign=True)
    mean = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
    records = []
    with torch.autocast('cpu', dtype=torch.bfloat16):
        for seq, start in [('kitti/09', 640), ('7scenes/office', 256)]:
            source = root/'evaluation/lingbot2_vs_abot_20261130/data'/seq/'manifest.json'
            paths = json.loads(source.read_text())['images']
            transport = FeatureTransport(small, 'cpu')
            for offset in (0, 1, 3, 6):
                image = load_images([paths[start + offset]], 512, 288)[0]
                lo = F.interpolate(image, size=low_hw, mode='bilinear', align_corners=False, antialias=True)
                coarse = encoder((lo-mean)/std)['x_norm_patchtokens'][0].float()
                fine = encoder((image-mean)/std)['x_norm_patchtokens']
                target = pool_features(fine, (18, 32), small)[0]
                if offset == 0:
                    transport.fit(coarse, target)
                    continue
                corrected = transport.apply(coarse)
                before = F.cosine_similarity(coarse, target, dim=-1)
                after = F.cosine_similarity(corrected, target, dim=-1)
                record = dict(sequence=seq, anchor=start, frame=start+offset,
                              raw_cosine=before.mean().item(), corrected_cosine=after.mean().item(),
                              fraction_improved=(after>before+1e-4).float().mean().item())
                records.append(record)
                print(json.dumps(record), flush=True)
    args.output.write_text(json.dumps(dict(read_width=args.width, records=records), indent=2))


if __name__ == '__main__':
    main()
