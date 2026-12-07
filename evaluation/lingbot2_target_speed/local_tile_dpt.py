"""Native low-grid depth and a paired, full-coordinate DPT correction restricted to selected image tiles."""
import torch
from torch.nn import functional as F

from lingbot_map2.heads.utils import create_uv_grid, position_grid_to_embed


H,W=18,32
TH,TW=3,4
CH,CW=5,6
PATCH=16


def crop_indices(starts_y,starts_x,height,width,full_width):
    y=starts_y[:,None,None]+torch.arange(height,device=starts_y.device)[None,:,None]
    x=starts_x[:,None,None]+torch.arange(width,device=starts_y.device)[None,None,:]
    return y*full_width+x


class ImagePosition:
    """Gather a crop from cached separable full-image sinusoidal positions, including the fusion output."""
    def __init__(self):
        self.buffers={}
        self.coarse_depth_read=None

    def apply(self, x, starts_y, starts_x, copies, ratio):
        n,c,h,w=x.shape
        sy,sx=h//CH,w//CW
        fh,fw=H*sy,W*sx
        assert sy*CH==h and sx*CW==w
        key=(c,fh,fw,x.device,x.dtype)
        if key not in self.buffers:
            # Use the native UV and embedding functions, then cache independent x/y components.
            grid=create_uv_grid(fw,fh,aspect_ratio=W/H,dtype=x.dtype,device=x.device)
            px=position_grid_to_embed(grid[:1],c)[0,:,:c//2]
            py=position_grid_to_embed(grid[:,:1],c)[:,0,c//2:]
            self.buffers[key]=px,py
        px,py=self.buffers[key]
        ix=starts_x[:,None]*sx+torch.arange(w,device=x.device)[None]
        iy=starts_y[:,None]*sy+torch.arange(h,device=x.device)[None]
        split=c//2
        grouped=x.reshape(copies,len(starts_y),c,h,w)
        first=grouped[:,:,:split]+px[ix].transpose(1,2)[None,:,:,None,:]*ratio
        second=grouped[:,:,split:]+py[iy].transpose(1,2)[None,:,:,:,None]*ratio
        return torch.cat((first,second),dim=2).reshape(n,c,h,w)


def crop_features(features, grid, tiles, starts_y, starts_x, paired):
    ncoarse=grid[0]*grid[1]
    n=len(tiles)
    iy=tiles//8*TH
    ix=tiles%8*TW
    cells=crop_indices(starts_y,starts_x,CH,CW,W)
    y,x=cells//W,cells%W
    sample_grid=torch.stack((2.*(x+.5)/W-1,2.*(y+.5)/H-1),dim=-1)
    insert=crop_indices(iy-starts_y,ix-starts_x,TH,TW,CW).flatten(1)
    batch=torch.arange(n,device=tiles.device)[:,None]
    result=[]
    for feature in features:
        coarse=feature[0,0,5:5+ncoarse].T.reshape(1,-1,*grid)
        # A single source image and one output with the n windows stacked along height.
        cut=F.grid_sample(coarse,sample_grid.reshape(1,n*CH,CW,2),padding_mode='border',align_corners=False)
        cut=cut.reshape(-1,n,CH*CW).permute(1,2,0).contiguous()
        patched=cut.clone() if paired else cut
        patched[batch,insert]=feature[0,0,5+ncoarse:].reshape(n,TH*TW,-1)
        tokens=torch.cat((cut,patched),dim=0) if paired else patched
        result.append(tokens[:,None])
    return result


def decode_tiles(head,original_forward,features,images,patch_start_idx,coarse_grid,tile_ids,*,paired=True,position=None):
    """Decode exact coarse features, then refine only selected pixels in their original resolution.

    paired=True cancels the crop's scale and border bias by subtracting a coarse-only crop with
    the same context and coordinates. Both methods align the residual to the untouched halo.
    """
    if images.shape[:2]!=(1,1) or images.shape[-2:]!=(288,512) or patch_start_idx!=5:
        raise ValueError('Local DPT expects one 288x512 image and five special tokens')
    low_hw=(coarse_grid[0]*PATCH,coarse_grid[1]*PATCH)
    low_rgb=F.interpolate(images[0],size=low_hw,mode='bilinear',align_corners=False,antialias=True)[None]
    nc=5+coarse_grid[0]*coarse_grid[1]
    low_pred,low_conf=original_forward([v[:,:,:nc] for v in features],images=low_rgb,patch_start_idx=5)
    z=F.interpolate(low_pred.reshape(1,1,*low_hw),images.shape[-2:],mode='bilinear',align_corners=False)[0,0]
    if position is not None:
        position.coarse_depth_read=z
    confidence=F.interpolate(low_conf.reshape(1,1,*low_hw),images.shape[-2:],mode='bilinear',align_corners=False)[0,0]
    n=len(tile_ids)
    if not n:
        return z[None,None,:,:,None],confidence[None,None]
    iy,ix=tile_ids//8*TH,tile_ids%8*TW
    starts_y=(iy-1).clamp(0,H-CH)
    starts_x=(ix-1).clamp(0,W-CW)
    crops=crop_features(features,coarse_grid,tile_ids,starts_y,starts_x,paired)
    copies=2 if paired else 1
    source=crop_indices(starts_y*PATCH,starts_x*PATCH,CH*PATCH,CW*PATCH,W*PATCH)
    crop_rgb=images[0,0].reshape(3,-1)[:,source].permute(1,0,2,3)
    if paired:
        crop_rgb=crop_rgb.repeat(2,1,1,1)
    previous=head._apply_pos_embed
    position=ImagePosition() if position is None else position
    def absolute_pos(x,W,H,ratio=.1):
        return position.apply(x,starts_y,starts_x,copies,ratio)
    head._apply_pos_embed=absolute_pos
    try:
        pred,_=original_forward(crops,images=crop_rgb[:,None],patch_start_idx=0)
    finally:
        head._apply_pos_embed=previous
    log_z=pred.reshape(copies,n,CH*PATCH,CW*PATCH).clamp_min(1e-7).log()
    reference=log_z[0] if paired else z.flatten()[source].clamp_min(1e-7).log()
    residual=log_z[-1]-reference
    ly=(iy-starts_y)*PATCH
    lx=(ix-starts_x)*PATCH
    centers=crop_indices(ly,lx,TH*PATCH,TW*PATCH,CW*PATCH).flatten(1)
    batch=torch.arange(n,device=z.device)[:,None]
    # A robust median of the unchanged ring anchors low-frequency scene scale.
    ring=residual.reshape(n,-1).clone()
    ring[batch,centers]=torch.nan
    bias=ring.nanmedian(dim=1).values[:,None]
    correction=(residual.reshape(n,-1)[batch,centers]-bias).clamp(-.25,.25)
    target=crop_indices(iy*PATCH,ix*PATCH,TH*PATCH,TW*PATCH,W*PATCH).flatten(1)
    refined=z.flatten().clone()
    refined[target]=z.flatten()[target]*correction.exp()
    return refined.reshape(1,1,H*PATCH,W*PATCH,1),confidence[None,None]


def decode_linear(original_forward,features,images,patch_start_idx,grid,tiles,*,position=None):
    """Transfer a within-frame, locally observed depth response to the optional fine query residual."""
    gh,gw=grid
    n=len(tiles)
    nbase=gh*gw
    low_hw=(gh*PATCH,gw*PATCH)
    rgb=F.interpolate(images[0],low_hw,mode='bilinear',align_corners=False,antialias=True)[None]
    low,conf=original_forward([level[:,:,:5+nbase] for level in features],images=rgb,patch_start_idx=patch_start_idx)
    coarse=low.reshape(1,1,*low_hw)
    z=F.interpolate(coarse,(H*PATCH,W*PATCH),mode='bilinear',align_corners=False).flatten()
    if position is not None:
        position.coarse_depth_read=z
    confidence=F.interpolate(conf.reshape_as(coarse),(H*PATCH,W*PATCH),mode='bilinear',align_corners=False)
    if not n:
        return z.view(1,1,H*PATCH,W*PATCH,1),confidence
    # Current native low-grid predictions, pooled in log depth to give one target per coarse feature.
    zpatch=F.avg_pool2d(coarse.clamp_min(1e-7).log(),PATCH).flatten()
    y0,x0=tiles//8*TH,tiles%8*TW
    loc=crop_indices(y0,x0,TH,TW,W).flatten()
    ry=((loc//W+.5)*gh/H-.5).clamp(0,gh-1)
    rx=((loc%W+.5)*gw/W-.5).clamp(0,gw-1)
    dy,dx=torch.meshgrid(torch.arange(-1,2,device=tiles.device),torch.arange(-1,2,device=tiles.device),indexing='ij')
    ny=ry.round().long()[:,None]+dy.flatten()[None]
    nx=rx.round().long()[:,None]+dx.flatten()[None]
    near=ny.clamp(0,gh-1)*gw+nx.clamp(0,gw-1)
    # A sketch of the actual dense-decoder inputs at two scales keeps the local solve inexpensive.
    raw=[layer[0,0,5:,::8].float() for layer in (features[0],features[2])]
    sketch=torch.cat(tuple(F.normalize(layer,dim=-1) for layer in raw),dim=-1)
    local=sketch[:nbase][near]
    centered=local-local.mean(dim=1,keepdim=True)
    gram=centered @ centered.transpose(1,2)
    eig_scale=gram.diagonal(dim1=1,dim2=2).mean(1).clamp_min(1e-5)
    gram=gram+torch.eye(9,device=gram.device)[None]*eig_scale[:,None,None]*.15
    targets=zpatch[near]
    centered_z=targets-targets.mean(dim=1,keepdim=True)
    dual=torch.linalg.solve_ex(gram,centered_z[:,:,None]).result
    q00=ry.floor().long()*gw+rx.floor().long()
    q01=ry.floor().long()*gw+rx.ceil().long()
    q10=ry.ceil().long()*gw+rx.floor().long()
    q11=ry.ceil().long()*gw+rx.ceil().long()
    wy,wx=(ry-ry.floor())[:,None],(rx-rx.floor())[:,None]
    def interp(layer):
        value=(1-wy)*((1-wx)*layer[q00]+wx*layer[q01])+wy*((1-wx)*layer[q10]+wx*layer[q11])
        return F.normalize(value,dim=-1)
    reference=torch.cat(tuple(interp(layer) for layer in raw),dim=-1)
    delta=sketch[nbase:]-reference
    dz=((delta[:,None] @ centered.transpose(1,2)) @ dual).flatten()
    # Extrapolation is capped by the observed variation in that local neighbourhood.
    limit=targets.std(dim=1,unbiased=False).clamp(max=.2)
    dz=torch.minimum(torch.maximum(dz,-limit),limit)
    dz=F.interpolate(dz.reshape(n,1,TH,TW),(TH*PATCH,TW*PATCH),mode='bilinear',align_corners=False).flatten(1)
    pixels=crop_indices(y0*PATCH,x0*PATCH,TH*PATCH,TW*PATCH,W*PATCH).flatten(1)
    output=z.clone()
    output[pixels]=z[pixels]*dz.exp()
    return output.view(1,1,H*PATCH,W*PATCH,1),confidence
