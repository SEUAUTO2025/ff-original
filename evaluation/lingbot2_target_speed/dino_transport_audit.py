"""CPU feature fidelity of causal sparse encoders on released weights and real consecutive images."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import cosine_similarity

from dino_transport import EncoderTransport
from lingbot_map2.layers.dinov3 import build_encoder
from lingbot_map2.utils.load_fn import load_images


@torch.inference_mode()
def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--output',type=Path,required=True)
    args=args.parse_args()
    root=Path(__file__).resolve().parents[2]
    with torch.device('meta'):
        encoder=build_encoder(16,1024).eval()
    archive=torch.load(root/'weight/lingbot-map-v2-base-streaming/model_weights.pt',map_location='cpu',mmap=True,weights_only=True)
    prefix='aggregator.patch_embed.'
    encoder.load_state_dict({k[len(prefix):]:v for k,v in archive.get('model',archive).items()
                             if k.startswith(prefix)},strict=True,assign=True)
    encoder.rope_embed._init_weights()
    mean=torch.tensor([.485,.456,.406]).view(1,3,1,1)
    std=torch.tensor([.229,.224,.225]).view_as(mean)
    torch.set_num_threads(4)
    result=[]
    with torch.autocast('cpu',dtype=torch.bfloat16):
        for seq,start in [('7scenes/office',256),('kitti/09',640),('7scenes/stairs',128)]:
            paths=json.loads((root/'evaluation/lingbot2_vs_abot_20261130/data'/seq/'manifest.json').read_text())['images']
            variants={mode:EncoderTransport(encoder,mode,4,4) for mode in
                      ('spatial','paired','innovation','bridgeplain','bridge','shift','kernel','bridgekernel','atlas','atlasshift')}
            for offset in (0,1,3):
                pixels=(load_images([paths[start+offset]],448,256)[0]-mean)/std
                truth=encoder(pixels)['x_norm_patchtokens'].float()
                if offset==0:
                    for mode,branch in variants.items():
                        branch.persistent=True
                        exact=branch.forward(pixels).float()
                        assert torch.equal(exact,truth),(mode,float((exact-truth).abs().max()))
                        branch.persistent=False
                for mode,branch in variants.items():
                    approx=branch.forward(pixels).float()
                    score=dict(scene=seq,frame_offset=offset,mode=mode,
                               cosine=float(cosine_similarity(approx,truth,dim=-1).mean()),
                               mae=float((approx-truth).abs().mean()))
                    result.append(score)
                    print(score,flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
