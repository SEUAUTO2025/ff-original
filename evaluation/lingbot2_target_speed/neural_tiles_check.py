"""CPU check of protected coarse representations under two spatial routing choices."""
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from lingbot_map2.layers.block import Block
from lingbot_map2.layers.dinov3 import build_encoder
from lingbot_map2.layers.rope import DinoV3RotaryPositionEmbedding2D, WanRotaryPosEmbed
from lingbot_map2.utils.load_fn import load_images
from neural_tiles import NeuralTileStream, dense_features, isolated_attention


def decoder_check(state):
    from torch.nn import functional as F
    from lingbot_map2.heads.dpt_head import DPTHead
    from lingbot_map2.heads.utils import create_uv_grid,position_grid_to_embed
    from local_tile_dpt import ImagePosition,crop_indices,decode_tiles,decode_linear
    from neural_tiles import fine_patch_ids
    head=DPTHead(dim_in=2048,patch_size=16,output_dim=2,activation='exp',conf_activation='expp1').eval()
    head.load_state_dict({k.removeprefix('depth_head.'):v for k,v in state.items() if k.startswith('depth_head.')},assign=True)
    rgb=torch.rand(1,1,3,288,512)
    grid=(9,16)
    tiles=torch.tensor([0,10,18,34,47])
    fine=fine_patch_ids(tiles)
    coords=ImagePosition()
    sy=(tiles//8*3-1).clamp(0,13)
    sx=(tiles%8*4-1).clamp(0,26)
    crop=coords.apply(torch.zeros(len(tiles),256,5,6),sy,sx,1,.1)
    full=position_grid_to_embed(create_uv_grid(32,18,aspect_ratio=32/18),256).reshape(-1,256)
    expected=full[crop_indices(sy,sx,5,6,32)].permute(0,3,1,2)*.1
    torch.testing.assert_close(expected,crop)
    base=[torch.randn(1,1,149,2048) for _ in range(4)]
    mixed=[]
    for level in base:
        dense=F.interpolate(level[0,0,5:].T.reshape(1,2048,*grid),(18,32),mode='bilinear',align_corners=False)
        selected=dense.flatten(2).transpose(1,2).index_select(1,fine)
        mixed.append(torch.cat((level,selected[:,None]),dim=2))
    baseline,confidence=decode_tiles(head,head.forward,base,rgb,5,grid,tiles[:0])
    pair,c1=decode_tiles(head,head.forward,mixed,rgb,5,grid,tiles,position=coords)
    linear,c2=decode_linear(head.forward,mixed,rgb,5,grid,tiles)
    assert torch.equal(c1,confidence) and torch.equal(c2,confidence)
    errors=[float(((baseline-z).abs()/baseline).mean()) for z in (pair,linear)]
    assert max(errors)<1e-6
    return dict(relative_identity_error_paired_and_linear=errors,absolute_uv_max_diff=float((crop-expected).abs().max()))


@torch.inference_mode()
def main():
    root=Path(__file__).resolve().parents[2]
    torch.set_num_threads(2)
    torch.manual_seed(13)
    state=torch.load(root/'weight/lingbot-map-v2-base-streaming/model_weights.pt',weights_only=True,mmap=True,map_location='cpu')
    state=state.get('model',state)
    def load_part(module,prefix):
        module.load_state_dict({k.removeprefix(prefix):v for k,v in state.items() if k.startswith(prefix)},assign=True)
        return module.eval()
    encoder=load_part(build_encoder(16,1024),'aggregator.patch_embed.')
    frame=load_part(Block(1024,16,rope=DinoV3RotaryPositionEmbedding2D()),'aggregator.frame_blocks.0.')
    agg=SimpleNamespace(patch_embed=encoder,
        camera_token=state['aggregator.camera_token'],register_token=state['aggregator.register_token'],
        rope3d=WanRotaryPosEmbed(attention_head_dim=64,patch_size=(1024,32,32),max_seq_len=1024,spatial_normalize_coords='max',theta=10000.),
        _resnet_mean=torch.tensor([.485,.456,.406]).reshape(1,1,3,1,1),
        _resnet_std=torch.tensor([.229,.224,.225]).reshape(1,1,3,1,1))
    for block in encoder.blocks:
        isolated_attention(block.attn,149,209,True)
    isolated_attention(frame.attn,149,209,False)
    paths=json.loads((root/'evaluation/lingbot2_vs_abot_20261130/data/7scenes/office/manifest.json').read_text())['images']
    rgb=load_images(paths[256:257],512,288)
    protected={}
    choices={}
    for route in ('coarse','fixed','energy'):
        stream=object.__new__(NeuralTileStream)
        stream.model=SimpleNamespace(_native=SimpleNamespace(aggregator=agg))
        stream.grid=(9,16)
        stream.low_hw=(144,256)
        stream.route=route
        stream.budget=0 if route=='coarse' else 5
        with torch.autocast('cpu',dtype=torch.bfloat16):
            embed,positions,temporal=stream.mixed_embed(rgb,80)
            depth_input=dense_features([torch.cat((embed,embed),dim=-1)[:,None]],stream.grid,stream.fine,False)[0]
            assert depth_input.shape==(1,1,581,2048) and torch.isfinite(depth_input).all()
            assert embed.shape[1]==temporal.shape[1]==149+12*stream.budget
            protected[route] = (embed[:,:149].float(),frame(embed,pos=positions)[:,:149].float())
            choices[route]=stream.selected.tolist()
    assert choices['fixed']!=choices['energy']
    delta=[(a-b).abs().max().item() for a,b in zip(protected['fixed'],protected['energy'])]
    assert max(delta)<1e-5,delta
    print(json.dumps(dict(clip='7scenes/office',image_id=256,dtype='CPU BF16',selected_tile_ids=choices,
        max_abs_diff_routed_coarse_dino_and_first_frame=delta,
        decoders=decoder_check(state),
        relative_diff_zero_extra_vs_fixed=[float((a-b).norm()/a.norm()) for a,b in zip(protected['coarse'],protected['fixed'])]),indent=2))


if __name__=='__main__':
    main()
