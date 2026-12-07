"""One neural pass over coarse image patches and original-resolution patches from selected tiles."""
from functools import partial
from types import MethodType

import torch
from torch.nn import functional as F

from grid import SIZES, PairedGridCache, Stream, representative_ids
from lingbot_map2.layers.flashinfer_cache import PagedKVCache


HIGH = (18, 32)
TILE = (3, 4)
BUDGET = 5


def fine_patch_ids(tile_ids):
    y = (tile_ids // 8)[:, None, None] * TILE[0] + torch.arange(TILE[0], device=tile_ids.device)[None, :, None]
    x = (tile_ids % 8)[:, None, None] * TILE[1] + torch.arange(TILE[1], device=tile_ids.device)[None, None, :]
    return (y * HIGH[1] + x).flatten()


class MixedTokenCache(PairedGridCache):
    """Exact native commits and a compact, spatially balanced bank of native keyframe tokens for reads."""
    def __init__(self, grid, budget, **kwargs):
        self.full = PagedKVCache(**kwargs)
        device = kwargs['device']
        keep = representative_ids(HIGH, grid, device)
        extra = budget * TILE[0] * TILE[1]
        n = len(keep) - 5 + extra
        if extra:
            # Fixed, distinct history samples independent of how the current-frame budget is routed.
            eligible = torch.ones(5 + HIGH[0]*HIGH[1], dtype=torch.bool, device=device)
            eligible[keep] = False
            ids = torch.arange(len(eligible),device=device)[eligible]
            keep = torch.cat((keep,ids[(2*torch.arange(extra,device=device)+1)*len(ids)//(2*extra)]))
        self.low = PagedKVCache(**dict(kwargs, patches=n))
        self.read_low = False
        self.sample = keep


class QueryOnlyCache(MixedTokenCache):
    """Current fine features can read the reference bank without becoming K/V themselves."""
    def __init__(self, grid, budget, **kwargs):
        super().__init__(grid,0,**kwargs)
        self.context=grid[0]*grid[1]+5
        count=self.context+budget*TILE[0]*TILE[1]
        query_indptr=torch.tensor([0,count],dtype=torch.int32,device=kwargs['device'])
        original=self.low.wrapper.plan
        def plan(_q,*args,**opts):
            return original(query_indptr,*args,**opts)
        self.low.wrapper.plan=plan

    def write(self,layer,k,v):
        if self.read_low:
            self.low.write(layer,k[:self.context],v[:self.context])
        else:
            super().write(layer,k,v)


def _dino_query_only(self,x,rope=None):
    if x.shape[1] != self.tile_sequence_length:
        return type(self).forward(self,x,rope)
    b,n,c=x.shape
    qkv=self.qkv(x).reshape(b,n,3,self.num_heads,c//self.num_heads)
    q,k,v=(t.transpose(1,2) for t in qkv.unbind(2))
    if self.use_qk_norm:
        q,k=self.q_norm(q),self.k_norm(k)
    if rope is not None:
        q,k=self.apply_rope(q,k,rope)
    context=self.tile_context_length
    output=F.scaled_dot_product_attention(q,k[:,:,:context],v[:,:,:context])
    return self.proj_drop(self.proj(output.transpose(1,2).reshape_as(x)))


def _frame_query_only(self,x,pos=None):
    if x.shape[1] != self.tile_sequence_length:
        return type(self).forward(self,x,pos)
    q,k,v=self.project(x)
    if self.rope is not None:
        q,k=self.rope(q,pos),self.rope(k,pos)
    context=self.tile_context_length
    output=F.scaled_dot_product_attention(q,k[:,:,:context],v[:,:,:context])
    return self.proj_drop(self.proj(output.transpose(1,2).reshape_as(x)))


def isolated_attention(attn,context,total,dino):
    # The same Python code object is shared across all 24 layers. Capturing each old
    # bound forward separately creates identity guards and exhausts Dynamo's recompile budget.
    attn.tile_context_length=context
    attn.tile_sequence_length=total
    attn.forward=MethodType(_dino_query_only if dino else _frame_query_only,attn)


def frame_positions(grid, fine, device):
    gy, gx = grid
    y, x = torch.meshgrid(torch.arange(gy, device=device),torch.arange(gx, device=device),indexing='ij')
    coarse = torch.stack(((y+.5)*HIGH[0]/gy+.5,(x+.5)*HIGH[1]/gx+.5),dim=-1).reshape(-1,2)
    pos = torch.cat((coarse,torch.stack((fine//HIGH[1]+1,fine%HIGH[1]+1),dim=1)),dim=0)
    # Its rotary layer computes its spatial scale by max(position) across all rows. A
    # camera at (0,32) remains unrotated because native requires BOTH coordinates > 0;
    # it fixes the denominator to the original 32 regardless of which tiles are active.
    special=torch.zeros(5,2,device=device)
    special[0,1]=HIGH[1]
    return torch.cat((special,pos),dim=0)[None]


def dense_features(features, grid, fine, detail_only):
    coarse_count = grid[0]*grid[1]
    out=[]
    for feat in features:
        special = feat[:,:,:5]
        coarse = feat[0,0,5:5+coarse_count].T.reshape(1,-1,*grid)
        expanded = F.interpolate(coarse, HIGH, mode='bilinear', align_corners=False).flatten(2).transpose(1,2)
        if len(fine):
            precise = feat[0,:,5+coarse_count:]
            if detail_only:
                residual = (precise-expanded.index_select(1,fine)).reshape(1,-1,TILE[0]*TILE[1],precise.shape[-1])
                precise = expanded.index_select(1,fine) + (residual - residual.mean(dim=2,keepdim=True)).flatten(1,2)
            expanded.index_copy_(1,fine,precise)
        out.append(torch.cat((special,expanded[:,None]),dim=2))
    return out


class NeuralTileStream(Stream):
    def __init__(self,model,*,width,route,detail_only=False,local_decoder=None,budget=BUDGET,read_stages=24,**kwargs):
        super().__init__(model,**kwargs)
        self.low_hw=SIZES[width]
        self.grid=tuple(v//16 for v in self.low_hw)
        self.route=route
        self.budget=0 if route=='coarse' else budget
        self.detail_only=detail_only
        self.local_decoder=local_decoder
        self.read_stages=read_stages
        if local_decoder:
            from local_tile_dpt import ImagePosition
            self.dpt_position=ImagePosition()
        self.anchor_rgb=self.anchor_depth=self.anchor_conf=None
        self.region_prior=None
        self.count_reads=0
        self.tracking_stats=dict(reads=0,coarse_patches_per_read=self.grid[0]*self.grid[1],fine_patches_per_read=12*self.budget)

    @property
    def coarse_depth_read(self):
        return self.dpt_position.coarse_depth_read

    def select(self,rgb,low):
        device=rgb.device
        if self.route=='coarse':
            return torch.empty(0,dtype=torch.long,device=device)
        if self.route=='fixed':
            return torch.tensor([3,14,24,33,44],device=device)[:self.budget]
        if self.route=='cycle':
            return (torch.tensor([3,14,24,33,44],device=device)[:self.budget]+self.count_reads*13)%48
        if self.route=='prior' and self.region_prior is not None:
            return torch.as_tensor(self.region_prior,device=device).flatten().topk(self.budget).indices
        if self.route in ('policy','anchor'):
            from region_policy import preselect_tiles
            policy='pre_moved_detail' if self.route=='policy' else 'pre_anchor_alias'
            return preselect_tiles(rgb,self.anchor_depth,self.anchor_rgb,self.anchor_conf,budget=self.budget,policy=policy).reshape(-1)
        band=(rgb-F.interpolate(low,size=rgb.shape[-2:],mode='bilinear',align_corners=False)).abs().mean(1,keepdim=True)
        scores=F.avg_pool2d(band,(48,64)).flatten()
        return scores.topk(self.budget).indices

    def mixed_embed(self, images, start):
        agg=self.model._native.aggregator
        encoder=agg.patch_embed
        rgb=images[0]
        low=F.interpolate(rgb,self.low_hw,mode='bilinear',align_corners=False,antialias=True)
        tiles=self.select(rgb,low)
        self.fine=fine_patch_ids(tiles)
        self.selected=tiles
        mean,std=agg._resnet_mean[0],agg._resnet_std[0]
        tokens,_=encoder.prepare_tokens_with_masks((low-mean)/std)
        coarse_phase=encoder.rope_embed(H=self.grid[0],W=self.grid[1])
        if self.budget:
            image_tiles=rgb[0].reshape(3,6,48,8,64).permute(1,3,0,2,4)[tiles//8,tiles%8]
            extra=encoder.patch_embed((image_tiles-mean)/std).reshape(1,-1,tokens.shape[-1])
            tokens=torch.cat((tokens,extra),dim=1)
            native_phase=encoder.rope_embed(H=HIGH[0],W=HIGH[1])
            phase=tuple(torch.cat((c,h.index_select(0,self.fine)),dim=0) for c,h in zip(coarse_phase,native_phase))
        else:
            phase=coarse_phase
        for block in encoder.blocks:
            tokens=block([tokens],[phase])[0]
        patches=encoder.norm(tokens[:,encoder.n_storage_tokens+1:])
        tokens=torch.cat((agg.camera_token[:,1],agg.register_token[:,1],patches),dim=1)
        spatial=frame_positions(self.grid,self.fine,images.device)
        coarse_time=agg.rope3d(1,*self.grid,5,device=images.device,f_start=start,f_end=start+1).reshape(1,-1,32)
        if self.budget:
            high_time=agg.rope3d(1,*HIGH,5,device=images.device,f_start=start,f_end=start+1).reshape(1,-1,32)
            coarse_time=torch.cat((coarse_time,high_time.index_select(1,self.fine+5)),dim=1)
        return tokens,spatial,coarse_time

    def _online(self,frame,*,persistent):
        if self._paged is not None:
            self._paged.read_low=not persistent
        if persistent:
            pred=super()._online(frame,persistent=True)
            if pred is not None and self.route in ('policy','anchor'):
                dev=self.model.device
                self.anchor_rgb=self.model.prepare(frame)[0,-1:].to(dev).clone()
                self.anchor_depth=torch.as_tensor(pred['depth'][-1],device=dev).reshape(1,1,288,512).clone()
                self.anchor_conf=torch.as_tensor(pred['depth_conf'][-1],device=dev).reshape(1,1,288,512).clone()
            return pred
        if self.read_stages<24:
            from early_tile_queries import transient
            # Same stream transaction/rollback boundary as all native read-only arrivals.
            pred=transient(self,frame,self.read_stages)
            self.count_reads+=1
            self.tracking_stats['reads']=self.count_reads
            return pred
        native=self.model._native
        def hook(_module,args):
            return (dense_features(args[0],self.grid,self.fine,self.detail_only),*args[1:])
        previous_forward=native.depth_head.forward
        handle=None
        if self.local_decoder:
            from local_tile_dpt import decode_tiles, decode_linear
            def local_forward(aggregated_tokens_list,images,patch_start_idx,**opts):
                if self.local_decoder=='linear':
                    return decode_linear(previous_forward,aggregated_tokens_list,images,patch_start_idx,self.grid,self.selected,
                                         position=self.dpt_position)
                return decode_tiles(native.depth_head,previous_forward,aggregated_tokens_list,images,patch_start_idx,self.grid,self.selected,
                                    paired=self.local_decoder=='pair',position=self.dpt_position)
            native.depth_head.forward=local_forward
        else:
            handle=native.depth_head.register_forward_pre_hook(hook)
        # This API permits only one active stream per model. Native commits bypass both overrides.
        original=native.aggregator.embed
        native.aggregator.embed=self.mixed_embed
        try:
            pred=super()._online(frame,persistent=False)
        finally:
            native.aggregator.embed=original
            if handle is not None:
                handle.remove()
            else:
                native.depth_head.forward=previous_forward
        self.count_reads+=1
        self.tracking_stats['reads']=self.count_reads
        return pred


def install(model,name):
    route,width=name.split('_')
    read_stages=5 if route.endswith('short') else 12 if route.endswith('mid') else 24
    route=route.removesuffix('short').removesuffix('mid')
    budget=int(route[-1]) if route[-1].isdigit() else BUDGET
    if not 1<=budget<=5:
        raise ValueError('Tile budget must be in [1,5]')
    if route[-1].isdigit():
        route=route[:-1]
    local_decoder=next((tag for tag in ('pair','crop','linear') if route.endswith(tag)),None)
    if local_decoder:
        route=route.removesuffix(local_decoder)
    detail_only=route.endswith('detail')
    separate=route.startswith('safe')
    route=route.removeprefix('safe').removesuffix('detail')
    if route not in ('fixed','cycle','energy','policy','anchor','prior','coarse') or int(width) not in (256,320,384):
        raise ValueError(name)
    if (model.height,model.width)!=(288,512):
        raise ValueError('Tile coordinate system expects 288x512 inputs')
    grid=tuple(v//16 for v in SIZES[int(width)])
    model.local_layers=[]
    budget=0 if route=='coarse' else budget
    model.cache_factory=partial(QueryOnlyCache if separate else MixedTokenCache,grid,budget)
    if read_stages<24 and not separate:
        raise ValueError('Early exit requires isolated queries')
    if separate:
        agg=model._native.aggregator
        context=5+grid[0]*grid[1]
        total=context+budget*TILE[0]*TILE[1]
        for block in agg.patch_embed.blocks:
            isolated_attention(block.attn,context,total,True)
        for block in agg.frame_blocks:
            isolated_attention(block.attn,context,total,False)
    def create(owner,**kwargs):
        if owner._stream is not None:
            raise RuntimeError('An active stream already owns the model')
        owner._stream=NeuralTileStream(owner,width=int(width),route=route,detail_only=detail_only,local_decoder=local_decoder,budget=budget,read_stages=read_stages,**kwargs)
        return owner._stream
    model.create_stream=MethodType(create,model)
    return model
