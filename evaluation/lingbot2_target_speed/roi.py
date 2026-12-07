"""Query one uncertain region with frozen LingBot DINO; transfer observed inverse depth within that ROI."""
from types import MethodType
import cv2
import torch
from torch.nn import functional as F

from robust import RobustStream


TILE = (128, 192)
PATCH = 16


def choose_roi(unsupported):
    h, w = TILE
    score = F.avg_pool2d(unsupported[None, None].float(), (h,w), stride=32)[0,0]
    idx = int(score.argmax())
    row, col = divmod(idx, score.shape[1])
    return 32*row, 32*col, float(score[row,col])


def crop_features(agg, rgb, y, x):
    """DINO sees precisely the selected pixels with their native full-image rotary coordinates."""
    h, w = rgb.shape[-2:]
    crop = rgb[:,y:y+TILE[0],x:x+TILE[1]]
    encoder = agg.patch_embed
    rope = encoder.rope_embed
    original = rope.forward
    phases = original(H=h//PATCH, W=w//PATCH)
    def crop_phase(a):
        d = a.shape[-1]
        return a.reshape(h//PATCH,w//PATCH,d)[y//PATCH:(y+TILE[0])//PATCH,
                    x//PATCH:(x+TILE[1])//PATCH].reshape(-1,d).contiguous()
    subphase = tuple(crop_phase(a) for a in phases)
    rope.forward = lambda *, H,W: subphase
    try:
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=rgb.is_cuda):
            normalized = (crop[None]-agg._resnet_mean[0])/agg._resnet_std[0]
            return encoder(normalized)['x_norm_patchtokens'][0].float()
    finally:
        rope.forward = original


def supported_pixels(anchor, rgb, depth, conf, pose, rays):
    h,w = depth.shape
    x,y = rays
    K = anchor['K']
    z = depth.flatten()
    xyz = torch.stack(((x-K[0,2])*z/K[0,0], (y-K[1,2])*z/K[1,1], z))
    T = torch.as_tensor(anchor['w2c'],device=rgb.device) @ pose
    pts = T[:3,:3] @ xyz + T[:3,3:4]
    u = pts[0]*K[0,0]/pts[2].clamp_min(1e-6)+K[0,2]
    v = pts[1]*K[1,1]/pts[2].clamp_min(1e-6)+K[1,2]
    grid = torch.stack((2*u/(w-1)-1,2*v/(h-1)-1),dim=-1).reshape(1,h,w,2)
    color = F.grid_sample(anchor['rgb'][None],grid,align_corners=True)[0]
    return ((conf>0) & (pts[2].reshape(h,w)>0) & (grid[0].abs()<=1).all(-1)
            & ((color-rgb).abs().mean(dim=0)<.15))


def complete(depth, conf, trusted, feats):
    h,w = depth.shape
    def mean(x):
        return F.avg_pool2d(x[None,None].float(),PATCH)[0,0].flatten()
    good = trusted & (depth > 0) & depth.isfinite()
    fraction = mean(good)
    donors = fraction >= .125
    if not bool(donors.any()):
        return None
    inv = mean(torch.where(good,1/depth.clamp_min(1e-6),0))/fraction.clamp_min(.001)
    c = mean(torch.where(good,conf,0))/fraction.clamp_min(.001)
    yy,xx = torch.meshgrid(torch.arange(h//PATCH,device=depth.device).float(),
                           torch.arange(w//PATCH,device=depth.device).float(),indexing='ij')
    coords = torch.stack((yy.flatten(),xx.flatten()),dim=1)
    dist2 = (coords[:,None]-coords[None]).square().sum(-1)
    logits = -.3*dist2
    if feats is not None:
        desc = F.normalize(feats,dim=-1)
        logits = logits + 15*(desc @ desc.T)
    weights = (logits + fraction.clamp_min(.001).log()).masked_fill(~donors,-1e4).softmax(dim=-1)
    def up(x):
        return F.interpolate(x.view(1,1,h//PATCH,w//PATCH),size=(h,w),
                             mode='bilinear',align_corners=False)[0,0]
    prediction = up(weights @ inv).clamp_min(1e-6).reciprocal()
    confidence = up(weights @ c)
    return torch.where(trusted,depth,prediction),torch.where(trusted,conf,confidence)


class ROIStream(RobustStream):
    def __init__(self,model,*,feature,**kwargs):
        super().__init__(model,refresh_on_failure=True,**kwargs)
        self.feature=feature
        self.tracking_stats.update(roi_calls=0,roi_encoder_patches=0,replaced_pixels=0,
                                   regions_without_support=0,roi_proposals=0)

    def anchor_update(self,img,pred):
        from numpy.linalg import inv
        super().anchor_update(img,pred)
        self.anchor['rgb']=img.reshape(-1,3,*img.shape[-2:])[-1].to(self.output_device).clone()
        self.anchor['w2c']=inv(self.anchor['c2w'])

    @torch.inference_mode()
    def online(self,frame,*,persistent=True):
        s=self.tracking_stats
        before=s['tracked']
        pred=super().online(frame,persistent=persistent)
        if pred is None:
            return pred
        device=self.output_device
        masks=torch.zeros_like(torch.as_tensor(pred['depth_conf'],device=device),dtype=torch.bool)
        pred['repair_mask']=masks
        pred['warp_holes']=masks
        if persistent or s['tracked']==before:
            return pred
        rgb=self.model.prepare(frame)[0,0].to(device)
        h,w=rgb.shape[-2:]
        depth=torch.as_tensor(pred['depth'],device=device).reshape(h,w)
        conf=torch.as_tensor(pred['depth_conf'],device=device).reshape(h,w)
        pred['warp_holes']=(conf<=0).reshape(masks.shape)
        pose=torch.as_tensor(pred['poses_c2w'],device=device).reshape(4,4)
        trusted=supported_pixels(self.anchor,rgb,depth,conf,pose,self.rays)
        y,x,score=choose_roi(~trusted)
        if score<.12:
            return pred
        s['roi_proposals']+=1
        roi=(slice(y,y+TILE[0]),slice(x,x+TILE[1]))
        if not bool(trusted[roi].any()):
            s['regions_without_support']+=1
            return pred
        feats=None
        if self.feature:
            if self.model._compiled is not None:
                torch.compiler.cudagraph_mark_step_begin()
            feats=crop_features(self.model._native.aggregator,rgb.to(self.model.device),y,x).to(device)
            s['roi_encoder_patches']+=len(feats)
        result=complete(depth[roi],conf[roi],trusted[roi],feats)
        if result is None:
            s['regions_without_support']+=1
            return pred
        s['roi_calls']+=1
        masks.reshape(h,w)[roi]=~trusted[roi]
        s['replaced_pixels']+=int(masks.sum())
        for field,prior,value in zip(('depth','depth_conf'),(depth,conf),result):
            new=prior.clone()
            new[roi]=value
            new=new.reshape(pred[field].shape)
            pred[field]=new.numpy() if device.type=='cpu' else new
        return pred


def install(model,variant):
    if variant not in ('features','spatial'):raise ValueError(variant)
    cv2.setNumThreads(2)
    def create(owner,**kw):
        if owner._stream is not None:raise RuntimeError('active stream')
        owner._stream=ROIStream(owner,feature=variant=='features',**kw)
        return owner._stream
    model.create_stream=MethodType(create,model)
    return model
