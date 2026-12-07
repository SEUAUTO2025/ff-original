"""Execute fine read-only queries only up to an actual tap of the frozen multi-level depth head."""
import torch
from torch.nn import functional as F

from lingbot_map2.aggregator.base import finish_global, unpack_tokens
from lingbot_map2.aggregator.stream import prepare_global
from lingbot_map2.utils.pose_enc import decode_predictions


def add_short_plan(cache,context):
    """Both query shapes attend to the identical pending page table, initialized once per arrival."""
    if hasattr(cache,'short_workspace'):
        return
    import flashinfer
    cache.short_workspace=torch.empty_like(cache.workspace)
    short=flashinfer.BatchPrefillWithPagedKVCacheWrapper(cache.short_workspace,kv_layout='NHD',backend='fa2')
    base_plan=cache.wrapper.plan
    base_run=cache.wrapper.run
    short_q=torch.tensor([0,context],device=cache.device,dtype=torch.int32)
    def plan(q,*args,**kwargs):
        base_plan(q,*args,**kwargs)
        if cache.read_low:
            short.plan(short_q,*args,**kwargs)
    def run(q,*args,**kwargs):
        if cache.read_low and len(q)==context:
            return short.run(q,*args,**kwargs)
        return base_run(q,*args,**kwargs)
    cache.wrapper.plan=plan
    cache.wrapper.run=run


def complete_feature(value,grid,indices):
    if value.shape[2]>5+grid[0]*grid[1]:
        return value
    coarse=value[0,0,5:].T.reshape(1,-1,*grid)
    # Inputs are in original fine-grid coordinates with align_corners=False.
    y,x=indices//32,indices%32
    query=torch.stack((2*(x+.5)/32-1,2*(y+.5)/18-1),dim=-1).view(1,-1,1,2)
    fine=F.grid_sample(coarse.float(),query,padding_mode='border',align_corners=False)
    return torch.cat((value,fine[0,:,:,0].T[None,None].to(value.dtype)),dim=2)


def transient(stream,frame,stages):
    from neural_tiles import dense_features,frame_positions
    from local_tile_dpt import decode_tiles,decode_linear
    owner=stream.model
    rgb=owner.prepare(frame).to(owner.device,copy=True)
    if rgb.shape[:2]!=(1,1):
        raise ValueError('Expected a single read-only frame')
    pool=stream._paged
    pool.read_low=True
    cache=getattr(pool,'low',pool)
    cache.read_low=True
    coarse=5+stream.grid[0]*stream.grid[1]
    add_short_plan(cache,coarse)
    pool.begin()
    native=owner._native
    agg=native.aggregator
    features=[]
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=rgb.is_cuda):
        tokens,spatial,temporal=stream.mixed_embed(rgb,stream._count)
        for i,block in enumerate(agg.global_blocks):
            if i==stages:
                tokens=tokens[:,:,:coarse].contiguous()
                spatial=frame_positions(stream.grid,stream.fine[:0],rgb.device)
                temporal=temporal[:,:coarse].contiguous()
            n=tokens.shape[-2]
            local=agg.frame_blocks[i](tokens.reshape(1,n,-1),pos=spatial).reshape(1,1,n,-1)
            packed,q,k,v=(prepare_global(block,local,temporal) if owner._compiled is None
                          else owner._compiled[i][0](local,temporal))
            if hasattr(pool,'write_packed'):
                pool.write_packed(i,k,v)
            else:
                k=unpack_tokens(k,1,n,5)[0,:,0].transpose(0,1).to(pool.dtype)
                v=unpack_tokens(v,1,n,5)[0,:,0].transpose(0,1).to(pool.dtype)
                pool.write(i,k,v)
            out=pool.run(i,q[0].transpose(0,1).to(pool.dtype))
            packed=finish_global(block,packed,out) if owner._compiled is None else owner._compiled[i][1](packed,out)
            tokens=unpack_tokens(packed,1,n,5)
            if i in (4,11,17,23):
                features.append(torch.cat((local,tokens),dim=-1))
    with torch.autocast('cuda',enabled=False):
        poses,_=native.camera_head(features[-1].float(),stream._camera)
        levels=[complete_feature(f.float(),stream.grid,stream.fine) for f in features]
        if stream.local_decoder=='linear':
            z,conf=decode_linear(native.depth_head.forward,levels,rgb,5,stream.grid,stream.selected,position=stream.dpt_position)
        elif stream.local_decoder:
            z,conf=decode_tiles(native.depth_head,native.depth_head.forward,levels,rgb,5,stream.grid,stream.selected,
                                paired=stream.local_decoder=='pair',position=stream.dpt_position)
        else:
            z,conf=native.depth_head(dense_features(levels,stream.grid,stream.fine,stream.detail_only),images=rgb.float(),patch_start_idx=5)
        pred=decode_predictions(dict(pose_enc=poses,depth=z,depth_conf=conf),(288,512),output_device=stream.output_device)
        idx=torch.tensor([stream._count],device=stream.output_device)
        pred['frame_indices']=idx.numpy() if idx.device.type=='cpu' else idx
    return pred
