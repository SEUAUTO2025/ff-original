"""Allocate a fixed encoder and trunk lattice to nonuniform image rays in one forward pass."""
import math
from types import MethodType

import numpy as np
import torch
from torch.nn import functional as F

from grid import GridStream, SIZES, Stream, restore_grid
from lingbot_map2.layers.flashinfer_cache import PagedKVCache
from lingbot_map2.layers.rope import get_1d_rotary_pos_embed


def axis_knots(importance, strength):
    """End points and the central patch band stay fixed, including the optical centre."""
    n = importance.numel()
    cuts = sorted({0, 1, n//2-1, (n+1)//2+1, n-1, n})
    pieces = []
    for left, right in zip(cuts, cuts[1:]):
        span = right-left
        score = importance[left:right].float()
        if span < 2 or (left == n//2-1 and right == (n+1)//2+1) or strength == 0:
            edges = torch.arange(span+1, device=score.device).float()
        else:
            score = (score-score.mean()) / score.std(unbiased=False).clamp_min(1e-4)
            mass = 1 + strength*score.tanh()
            cdf = F.pad(mass.cumsum(0), (1,0)) / mass.sum() * span
            target = torch.arange(span+1, device=score.device).float()
            j = (torch.searchsorted(cdf, target, right=True)-1).clamp(0, span-1)
            edges = j + (target-cdf[j])/(cdf[j+1]-cdf[j]).clamp_min(1e-5)
        pieces.append((edges[:-1]+left)/n)
    return torch.cat([*pieces, torch.ones(1,device=importance.device)])


def intervals(knots, source_size, output_size):
    """Area-aware triangular reconstruction from discrete source pixel centres."""
    unit = (torch.arange(output_size, device=knots.device).float()+.5) / output_size
    n = len(knots)-1
    idx = (unit*n).long().clamp_max(n-1)
    slope = n*(knots[idx+1]-knots[idx])
    src = (knots[idx]+(unit-idx/n)*slope)*source_size-.5
    radius = (slope*source_size/output_size).clamp_min(1)
    delta = (torch.arange(source_size,device=knots.device)[None]-src[:,None]).abs()
    weight = (1-delta/radius[:,None]).clamp_min(0)
    return weight/weight.sum(1,keepdim=True).clamp_min(1e-8)


def reverse_axis(knots, original_size):
    """Map original output pixel centres forward into the network's regular output grid."""
    unit = (torch.arange(original_size, device=knots.device).float()+.5)/original_size
    n=len(knots)-1
    idx=(torch.searchsorted(knots, unit, right=True)-1).clamp(0,n-1)
    return 2*(idx+(unit-knots[idx])/(knots[idx+1]-knots[idx]))/n-1


def grid_axes(edge, tile_hw, strength):
    h,w=tile_hw
    # Different directions carry independent information, e.g. a horizontal depth edge raises row density.
    row = F.adaptive_avg_pool2d((edge[:,:,1:]-edge[:,:,:-1]).abs().mean(1,keepdim=True),(h,1)).flatten()
    col = F.adaptive_avg_pool2d((edge[:,:,:,1:]-edge[:,:,:,:-1]).abs().mean(1,keepdim=True),(1,w)).flatten()
    return axis_knots(row,strength), axis_knots(col,strength)


def phases(agg, axes, start):
    cy,cx = ((k[1:]+k[:-1])*.5 for k in axes)
    h,w = len(cy),len(cx)
    # Physical positions are measured in the same low-grid units as the uniform prefix.
    y,x = torch.meshgrid(cy*h,cx*w,indexing='ij')
    pos = torch.stack((y,x),dim=-1).reshape(-1,2)
    # axis_knots fixes the first/last patches, so PositionGetter's normalizer sees max(H,W).
    spatial = torch.cat((pos.new_zeros(5,2),pos+.5),dim=0)[None]
    dino = agg.patch_embed.rope_embed
    norm = dino.normalize_coords
    divider = pos.new_tensor((h,w) if norm=='separate' else [max(h,w) if norm=='max' else min(h,w)]*2)
    coords = 2*(pos.to(dino.dtype)/divider.to(dino.dtype))-1
    angles = (2*math.pi*coords[:,:,None]/dino.periods[None,None]).flatten(1).tile(2)
    sincos = (angles.sin(),angles.cos())
    wan=agg.rope3d
    base=wan(1,h,w,5,device=cy.device,f_start=start,f_end=start+1).reshape(1,-1,wan.attention_head_dim//2)
    dt,dy,dx=wan.fhw_dim
    if wan.spatial_normalize_coords=='max':
        py,px=2*cy.double()*h/max(h,w)-1,2*cx.double()*w/max(h,w)-1
    else:
        py,px=cy.double()*h-.5+5,cx.double()*w-.5+5
    def polar(dim,centers):
        return get_1d_rotary_pos_embed(dim,centers,wan.theta,freqs_dtype=torch.float64).to(base.dtype)
    yy=polar(dy,py)[:,None].expand(h,w,-1).reshape(1,h*w,-1)
    xx=polar(dx,px)[None].expand(h,w,-1).reshape(1,h*w,-1)
    patch=torch.cat((base[:,5:,:dt//2],yy,xx),dim=-1)
    return sincos,spatial,torch.cat((base[:,:5],patch),dim=1)


def invert_prediction(pred, axes, hw, low_hw):
    if pred is None:
        return None
    sy,sx=(reverse_axis(k,size) for k,size in zip(axes,hw))
    gy,gx=torch.meshgrid(sy,sx,indexing='ij')
    grid=torch.stack((gx,gy),dim=-1)[None]
    for key in ('depth','depth_conf'):
        value=pred[key]
        z=torch.as_tensor(value, device=grid.device).reshape(-1,1,*low_hw)
        dense=F.grid_sample(z.float(),grid.expand(len(z),-1,-1,-1),padding_mode='border',align_corners=False)[:,0]
        dense=dense[...,None] if key=='depth' else dense
        pred[key]=dense.cpu().numpy() if isinstance(value,np.ndarray) else dense.to(value.device)
    # The camera head predicts field-of-view angles of the full image with a centred principal point.
    # These boundaries and the central band are identical under every warp.
    K=pred['intrinsics'].copy() if isinstance(pred['intrinsics'], np.ndarray) else pred['intrinsics'].clone()
    K[...,0,:] *= hw[1]/low_hw[1]
    K[...,1,:] *= hw[0]/low_hw[0]
    pred['intrinsics']=K
    return pred


class RayStream(GridStream):
    def __init__(self,model,width,route,strength,**kw):
        super().__init__(model,low_hw=SIZES[width],mixed=False,**kw)
        self.route,self.strength=route,strength
        self.last_axes=self.lagged_axes=None
        self.tracking_stats={'warped_frames':0,'width':width,'strength':strength}
        self.tile_hw=tuple(v//16 for v in self.low_hw)

    def _online(self,frame,*,persistent):
        rgb=self.owner.prepare(frame)[0].to(self.owner.device)
        # The native eight-image prefix is processed together on a uniform grid.
        axes=None
        if self.ready:
            if self.route=='image':
                image=F.avg_pool2d(rgb.float(),4)
                axes=grid_axes(image,self.tile_hw,self.strength)
            elif self.route=='stale':
                axes=self.lagged_axes
            elif self.route!='flat':
                axes=self.last_axes
        if axes is None:
            pred=super()._online(rgb[None],persistent=persistent)
        else:
            wy,wx=(intervals(k,high,low) for k,high,low in zip(axes,self.high_hw,self.low_hw))
            low=(wy @ rgb.float()) @ wx.T
            agg=self.owner._native.aggregator
            old_embed=agg.embed
            rope=agg.patch_embed.rope_embed
            old_dino=rope.forward
            if self.route!='raw':
                dino,spatial,time=phases(agg,axes,self._count)
                rope.forward=lambda **kwargs:dino
                def embed(images,start):
                    tokens,_,_=old_embed(images,start)
                    return tokens,spatial,time
                agg.embed=embed
            self.model=self.low_model
            try:
                pred=Stream._online(self,low[None],persistent=persistent)
            finally:
                self.model=self.owner
                agg.embed=old_embed
                rope.forward=old_dino
            pred=invert_prediction(pred,axes,self.high_hw,self.low_hw)
            self.tracking_stats['warped_frames']+=1
        if persistent and pred is not None and self.route not in ('image','flat'):
            z=torch.as_tensor(pred['depth'][-1],device=rgb.device).reshape(1,1,*self.high_hw)
            edge=F.avg_pool2d(z.float().clamp_min(1e-5).log(),4)
            self.lagged_axes=self.last_axes
            self.last_axes=grid_axes(edge,self.tile_hw,self.strength)
        return pred


def install(model, name):
    route,width=name.split('_')
    width=int(width)
    strength=.18 if route.endswith('weak') else .45
    route=route.removesuffix('weak')
    if width not in SIZES or route not in ('flat','anchor','raw','image','stale'):
        raise ValueError(name)
    model.local_layers=[]
    model.cache_factory=PagedKVCache
    def create(owner,**kw):
        if owner._stream is not None:raise RuntimeError('An active stream already owns this model')
        owner._stream=RayStream(owner,width,route,strength,**kw)
        return owner._stream
    model.create_stream=MethodType(create,model)
    return model
