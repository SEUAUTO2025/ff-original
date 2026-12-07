"""Track landmarks across arriving RGBs and consult a smaller neural readout on disocclusion."""
from functools import partial
from types import MethodType

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.nn import functional as F

from grid import GridStream, PairedGridCache, SIZES
from tracking import TrackingStream, grayscale, splat, tensor


class Landmarks:
    """Accumulate short optical-flow steps while all 3D points stay in the neural anchor gauge."""
    def __init__(self, anchor):
        self.gray = anchor['gray']
        self.uv = anchor['corners']
        self.xyz = anchor['xyz']
        self.K = anchor['k']

    def track(self, gray):
        if self.uv is None or len(self.uv) < 24:
            return None
        uv, status, err = cv2.calcOpticalFlowPyrLK(
            self.gray, gray, self.uv, None, winSize=(21, 21), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, .02))
        if uv is None:
            self.uv = None
            return None
        h, w = gray.shape
        u, v = uv.reshape(-1, 2).T
        valid = (status.ravel() == 1) & (err.ravel() < 28) & (u > 2) & (u < w-2) & (v > 2) & (v < h-2)
        self.gray, self.uv, self.xyz = gray, uv[valid], self.xyz[valid]
        if len(self.uv) < 24:
            return None
        ok, rv, tv, ids = cv2.solvePnPRansac(
            self.xyz, self.uv, self.K, None, iterationsCount=80,
            reprojectionError=2., confidence=.995, flags=cv2.SOLVEPNP_EPNP)
        if not ok or ids is None or len(ids) < max(18, .50*len(self.uv)):
            return None
        ids = ids.ravel()
        if np.prod(np.ptp(self.uv[ids,0], axis=0)) < .05*w*h:
            return None
        rv, tv = cv2.solvePnPRefineLM(self.xyz[ids], self.uv[ids], self.K, None, rv, tv)
        if not np.isfinite(rv).all() or not np.isfinite(tv).all():
            return None
        T = np.eye(4, dtype=np.float32)
        T[:3,:3], T[:3,3] = cv2.Rodrigues(rv)[0], tv.ravel()
        return T


def pose_encoding(template, pose):
    enc = template.clone()
    xyz_quat = np.r_[pose[:3,3], Rotation.from_matrix(pose[:3,:3]).as_quat()]
    enc.reshape(-1)[:7] = torch.as_tensor(xyz_quat, device=enc.device, dtype=enc.dtype)
    return enc


def neural_depth_in_anchor_grid(pred, anchor_K, rays, hw, device):
    """Align the low-net depth to anchor intrinsics before the visible-pixel scale solve."""
    h,w=hw
    low_k=tensor(pred['intrinsics'],device).reshape(3,3)
    x,y=rays
    u=(x-anchor_K[0,2])*(low_k[0,0]/anchor_K[0,0])+low_k[0,2]
    v=(y-anchor_K[1,2])*(low_k[1,1]/anchor_K[1,1])+low_k[1,2]
    grid=torch.stack((2*u/(w-1)-1,2*v/(h-1)-1),dim=-1).reshape(1,h,w,2)
    fields=torch.cat([tensor(pred[k],device).reshape(1,1,h,w) for k in ('depth','depth_conf')],dim=1)
    aligned=F.grid_sample(fields,grid,padding_mode='border',align_corners=True)[0]
    return aligned[0],aligned[1]*((grid[0].abs()<=1).all(-1))


class HybridStream(GridStream):
    def __init__(self, model, **kwargs):
        super().__init__(model, **kwargs)
        self.anchor = None
        self.rays = None
        self.landmarks = None
        self.pose_bias = None
        self.tracking_stats = dict(committed=0, readonly=0, tracked=0, pnp_fail=0,
                                   low_depth=0, low_pose=0, geometry_only=0,
                                   mean_coverage=0., mean_photo_support=0., mean_depth_scale=0.)

    def update_anchor(self, img, pred):
        TrackingStream.anchor_update(self, img, pred)
        self.anchor['rgb'] = img.reshape(-1,3,*img.shape[-2:])[-1].to(self.output_device).clone()
        self.landmarks = Landmarks(self.anchor)
        self.pose_bias = None

    @torch.inference_mode()
    def online(self, frame, *, persistent=True):
        self._check()
        if persistent or self.anchor is None:
            pred = super().online(frame, persistent=persistent)
            self.tracking_stats['committed'] += int(persistent)
            if persistent and pred is not None:
                self.update_anchor(self.owner.prepare(frame),pred)
            return pred
        img = self.owner.prepare(frame)
        if img.shape[1]!=1 or self.frame_count>=self.owner.config.max_frames:
            return super().online(frame,persistent=False)
        s=self.tracking_stats
        s['readonly']+=1
        a=self.anchor
        try:
            T=self.landmarks.track(grayscale(img))
        except cv2.error:
            T=None
        if T is None:
            s['pnp_fail']+=1
            s['low_pose']+=1
            pred=super().online(frame,persistent=False)
            if self.pose_bias is not None:
                dev=self.output_device
                pose=self.pose_bias @ tensor(pred['poses_c2w'],dev).reshape(4,4).cpu().numpy()
                enc=pose_encoding(tensor(pred['pose_enc'],dev),pose)
                pred['poses_c2w']=tensor(pose[None],dev)
                pred['pose_enc']=enc
                if dev.type=='cpu':
                    pred['poses_c2w'],pred['pose_enc']=pred['poses_c2w'].numpy(),enc.numpy()
            return pred
        s['tracked']+=1
        h,w = img.shape[-2:]
        dev=self.output_device
        depth,conf,coverage,src,vis=splat(a['point'],a['conf'],a['K'],h,w,tensor(T,dev),a['depth'],return_source=True)
        rgb=a['rgb'].reshape(3,-1)[:,src.reshape(-1)].reshape(3,h,w)
        residual=(rgb-img.reshape(3,h,w).to(dev)).abs().mean(0)
        support=vis & (residual<.15) & (conf>0)
        photo=float(support.float().mean())
        s['mean_coverage']+=(coverage-s['mean_coverage'])/s['tracked']
        s['mean_photo_support']+=(photo-s['mean_photo_support'])/s['tracked']
        pose=a['c2w'] @ np.linalg.inv(T)
        if coverage<.90 or photo<.85:
            s['low_depth']+=1
            low=super().online(frame,persistent=False)
            low_z,low_conf=neural_depth_in_anchor_grid(low,a['K'],self.rays,(h,w),dev)
            ok=(support & (low_z>0) & low_z.isfinite())[::4,::4]
            ratios=(depth[::4,::4]/low_z[::4,::4].clamp_min(1e-8))[ok]
            scale=float(torch.median(ratios).clamp(.4,2.5)) if ratios.numel()>=32 else 1.
            s['mean_depth_scale']+=(scale-s['mean_depth_scale'])/s['low_depth']
            depth=torch.where(support,depth,scale*low_z)
            conf=torch.where(support,conf,low_conf)
            low_pose=tensor(low['poses_c2w'],dev).reshape(4,4).cpu().numpy()
            self.pose_bias=pose @ np.linalg.inv(low_pose)
        else:
            s['geometry_only']+=1
            conf=conf*support
        pred=dict(poses_c2w=tensor(pose[None],dev),pose_enc=pose_encoding(a['pose_enc'],pose)[None],
                  intrinsics=a['K'][None].clone(),depth=depth.reshape(a['depth_shape']),
                  depth_conf=conf.reshape(a['conf_shape']),frame_indices=tensor([self._count],dev))
        return {k:v.cpu().numpy() for k,v in pred.items()} if dev.type=='cpu' else pred


def install(model, variant):
    variant_name, width = variant.split('_')
    if variant_name != 'geometry':
        raise ValueError(variant)
    low_hw = SIZES[int(width)]
    high_hw = (model.height, model.width)
    if high_hw != (288,512):
        raise ValueError('high grid must match the standard checkpoint')
    cv2.setNumThreads(2)
    model.local_layers=[]
    model.cache_factory=partial(PairedGridCache,tuple(n//16 for n in low_hw),tuple(n//16 for n in high_hw))
    model.metadata['hybrid_policy']=dict(public_hw=list(high_hw),fallback_hw=list(low_hw),minimum_visibility=.90,minimum_photometric_support=.85)
    def create(owner, **kwargs):
        if owner._stream is not None:
            raise RuntimeError('Close the active stream first')
        owner._stream=HybridStream(owner,low_hw=low_hw,mixed=True,**kwargs)
        return owner._stream
    model.create_stream=MethodType(create,model)
    return model
