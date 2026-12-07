"""Use image tracks against a neural RGB-D anchor, falling back to a native read on failure."""
from types import MethodType
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from scipy.spatial.transform import Rotation
from lingbot_map2.aggregator.stream import Stream


def tensor(v, device):
    return torch.as_tensor(v, device=device)


def grayscale(image):
    rgb = (image.reshape(-1, 3, *image.shape[-2:])[-1].permute(1, 2, 0) * 255).round().byte().contiguous().cpu().numpy()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def fit_pose(old, current, corners, points, K):
    if corners is None or len(corners) < 24:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 18, .02)
    uv, status, error = cv2.calcOpticalFlowPyrLK(old, current, corners, None,
            winSize=(21,21), maxLevel=3, criteria=criteria)
    if uv is None:
        return None
    uv = uv.reshape(-1,2)
    valid = (status.ravel() != 0) & (error.ravel() < 28) & np.isfinite(uv).all(axis=1)
    h,w=current.shape
    valid &= (uv[:,0]>=2) & (uv[:,0]<w-2) & (uv[:,1]>=2) & (uv[:,1]<h-2)
    if valid.sum() < 24:
        return None
    xyz = np.ascontiguousarray(points[valid])
    uv = np.ascontiguousarray(uv[valid])
    good,r,t,ids = cv2.solvePnPRansac(xyz, uv, K, None, iterationsCount=75, reprojectionError=2.,
                                        confidence=.995, flags=cv2.SOLVEPNP_EPNP)
    if not good or ids is None or len(ids)<18 or len(ids)/len(xyz)<.5:
        return None
    ids = ids.ravel()
    if np.prod(np.ptp(uv[ids],axis=0)) < .05*w*h:
        return None
    r,t = cv2.solvePnPRefineLM(xyz[ids],uv[ids],K,None,r,t)
    R = cv2.Rodrigues(r)[0]
    if not np.isfinite(R).all() or not np.isfinite(t).all():
        return None
    transform = np.eye(4,dtype=np.float32)
    transform[:3,:3]=R
    transform[:3,3]=t.ravel()
    return transform


def splat(points, conf, K, H, W, transform, fallback_depth, *, return_source=False):
    # Depth-sorted splat, with source index breaking ties deterministically.
    dtype = points.dtype
    target=transform[:3,:3] @ points + transform[:3,3:4]
    z=target[2].contiguous()
    x=K[0,0]*target[0]/z+K[0,2]
    y=K[1,1]*target[1]/z+K[1,2]
    ix=x.floor().long()
    iy=y.floor().long()
    src=torch.arange(H*W,device=z.device)
    packed=(z.float().view(torch.int32).long()<<32) | src
    sentinel=torch.iinfo(torch.int64).max
    buf=torch.full((H*W+1,),sentinel,dtype=torch.int64,device=z.device)
    live=(z>0) & z.isfinite()
    for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
        u,v=ix+dx,iy+dy
        weight=(1-(x-u).abs())*(1-(y-v).abs())
        valid=live & (u>=0)&(u<W)&(v>=0)&(v<H) & (weight>.02)
        target_id=torch.where(valid,v*W+u,H*W)
        buf.scatter_reduce_(0,target_id,packed,reduce='amin',include_self=True)
    chosen=buf[:-1]
    visible=chosen!=sentinel
    index=torch.where(visible,chosen & 0xffffffff,0)
    depth=torch.where(visible,z[index],0.).view(1,1,H,W)
    confidence=torch.where(visible,conf.reshape(-1)[index],0.).reshape(H,W)
    # Give disoccluded regions zero confidence, with a positive depth placeholder for dense scoring.
    for k in (3,9):
        neighbour=F.max_pool2d(depth,k,stride=1,padding=k//2)
        depth=torch.where(depth>0,depth,neighbour)
    depth=torch.where(depth>0,depth,fallback_depth.reshape(1,1,H,W))
    result=depth.reshape(H,W).to(dtype),confidence,float(visible.float().mean())
    if return_source:
        return (*result,index.reshape(H,W),visible.reshape(H,W))
    return result


class TrackingStream(Stream):
    estimate = staticmethod(fit_pose)
    def __init__(self,model,*,refresh_on_failure=False,**kwargs):
        super().__init__(model,**kwargs)
        self.refresh_on_failure=refresh_on_failure
        self.anchor=None
        self.rays=None
        self.tracking_stats=dict(committed=0,readonly=0,tracked=0,failures=0,pnp_fail=0,coverage_fail=0,read_only_anchor_refreshes=0,
                                 mean_coverage=0.,min_coverage=1.,mean_attempt_coverage=0.,coverage_attempts=0)

    def anchor_update(self,img,pred):
        dev=self.output_device
        h,w=img.shape[-2:]
        depth=tensor(pred['depth'][-1],dev).reshape(h,w).clone()
        K=tensor(pred['intrinsics'][-1],dev).clone()
        k=K.float().cpu().numpy()
        gray=grayscale(img)
        corners=cv2.goodFeaturesToTrack(gray, maxCorners=600, qualityLevel=.010, minDistance=7, blockSize=5)
        xyz=None
        if corners is not None:
            uv=corners.reshape(-1,2)
            ij=np.rint(uv).astype(np.int32)
            z=depth.cpu().numpy()[ij[:,1],ij[:,0]]
            good=np.isfinite(z)&(z>1e-5)
            corners=corners[good]
            u,v=uv[good].T
            z=z[good]
            xyz=np.ascontiguousarray(np.stack(((u-k[0,2])/k[0,0]*z,(v-k[1,2])/k[1,1]*z,z),axis=-1))
        if self.rays is None:
            y,x=torch.meshgrid(torch.arange(h,device=dev),torch.arange(w,device=dev),indexing='ij')
            self.rays=x.reshape(-1).float(),y.reshape(-1).float()
        x,y=self.rays
        flat=depth.reshape(-1)
        pts=torch.stack(((x-K[0,2])/K[0,0]*flat,(y-K[1,2])/K[1,1]*flat,flat))
        pose=tensor(pred['poses_c2w'][-1],dev).clone()
        self.anchor=dict(gray=gray,corners=corners,xyz=xyz,k=k,K=K,point=pts,depth=depth,
                         c2w=pose.cpu().numpy(),pose_enc=tensor(pred['pose_enc'][-1],dev).clone(),
                         conf=tensor(pred['depth_conf'][-1],dev).clone(),
                         depth_shape=pred['depth'][-1:].shape,conf_shape=pred['depth_conf'][-1:].shape)

    @torch.inference_mode()
    def online(self,frame,*,persistent=True):
        self._check()
        if persistent or self.anchor is None:
            pred=super().online(frame,persistent=persistent)
            if persistent:self.tracking_stats['committed']+=1
            if pred is not None and persistent:
                self.anchor_update(self.model.prepare(frame),pred)
            return pred
        img=self.model.prepare(frame)
        if img.shape[1]!=1 or self.frame_count>=self.model.config.max_frames:
            return super().online(frame,persistent=False)
        stats=self.tracking_stats
        stats['readonly']+=1
        a=self.anchor
        try:
            transform=self.estimate(a['gray'],grayscale(img),a['corners'],a['xyz'],a['k'])
        except cv2.error:
            transform=None
        if transform is not None:
            h,w=img.shape[-2:]
            depth,conf,coverage=splat(a['point'],a['conf'],a['K'],h,w,tensor(transform,self.output_device),a['depth'])
            stats['coverage_attempts']+=1
            stats['mean_attempt_coverage']+=(coverage-stats['mean_attempt_coverage'])/stats['coverage_attempts']
            if coverage>=.80:
                stats['tracked']+=1
                stats['mean_coverage']+=(coverage-stats['mean_coverage'])/stats['tracked']
                stats['min_coverage']=min(stats['min_coverage'],coverage)
                pose=a['c2w'] @ np.linalg.inv(transform)
                enc=a['pose_enc'].clone()
                enc[:7]=tensor(np.r_[pose[:3,3],Rotation.from_matrix(pose[:3,:3]).as_quat()],enc.device).float()
                out=dict(poses_c2w=tensor(pose,self.output_device)[None],pose_enc=enc[None],intrinsics=a['K'][None].clone(),
                         depth=depth.reshape(a['depth_shape']),depth_conf=conf.reshape(a['conf_shape']),
                         frame_indices=torch.tensor([self._count],device=self.output_device))
                return {k:v.cpu().numpy() for k,v in out.items()} if self.output_device.type=='cpu' else out
            stats['coverage_fail']+=1
        else:
            stats['pnp_fail']+=1
        stats['failures']+=1
        pred=super().online(frame,persistent=False)
        if self.refresh_on_failure:
            self.anchor_update(img,pred)
            stats['read_only_anchor_refreshes']+=1
        return pred

    def close(self):
        self.model.metadata['tracking_stats']=self.tracking_stats.copy()
        super().close()


def install(model,variant):
    if variant not in ('lk_pnp','lk_reanchor'):raise ValueError(variant)
    cv2.setNumThreads(2)
    def create(instance,**kwargs):
        if instance._stream is not None:raise RuntimeError('close active stream')
        instance._stream=TrackingStream(instance,refresh_on_failure=variant=='lk_reanchor',**kwargs)
        return instance._stream
    model.create_stream=MethodType(create,model)
