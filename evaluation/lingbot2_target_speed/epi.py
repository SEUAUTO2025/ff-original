"""Fuse consecutive RGB epipolar rotation with the absolute neural-map pose in SO(3)."""
from types import MethodType

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from robust import RobustStream
from tracking import grayscale, tensor


def homography_support(old_xy, current_xy):
    """Fraction of tracked pairs explained by one plane or a pure rotation."""
    H, mask = cv2.findHomography(old_xy, current_xy, cv2.RANSAC, .65, maxIters=500, confidence=.99)
    return float(np.mean(mask != 0)) if H is not None and mask is not None else 0.


def relative_pose(old, current, K, corners=None, *, direction=False, fast=False, planar_guard=False, stats=None):
    """Return the current-to-previous rotation only when triangulation has distributed support."""
    if fast:
        h,w=current.shape
        size=(w//2,h//2)
        old=cv2.resize(old,size,interpolation=cv2.INTER_AREA)
        current=cv2.resize(current,size,interpolation=cv2.INTER_AREA)
        K=K.copy()
        K[0]*=size[0]/w
        K[1]*=size[1]/h
        corners=cv2.goodFeaturesToTrack(old,300,.01,4,blockSize=3)
    elif corners is None:
        corners=cv2.goodFeaturesToTrack(old,600,.01,7,blockSize=5)
    min_inliers=30 if fast else 60
    if corners is None or len(corners)<min_inliers:
        return None
    uv,status,error=cv2.calcOpticalFlowPyrLK(old,current,corners,None,
            winSize=(15,15) if fast else (21,21),maxLevel=2 if fast else 3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,18,.02))
    if uv is None:
        return None
    h,w=current.shape
    good=(status.ravel()==1)&(error.ravel()<30)&np.isfinite(uv[:,0]).all(axis=1)
    if good.sum()<min_inliers:
        return None
    old_xy,cur_xy=corners[good,0],uv[good,0]
    E,mask=cv2.findEssentialMat(old_xy,cur_xy,K,method=cv2.USAC_MAGSAC,prob=.995,threshold=.3 if fast else .5)
    if E is None or E.shape!=(3,3) or mask is None:
        return None
    # recoverPose rejects farther than 50-baseline points, preventing confident pure-rotation
    # updates from an essential matrix with unobservable translation.
    n,R,t,mask=cv2.recoverPose(E,old_xy,cur_xy,K,mask=mask)
    valid=mask.ravel()>0
    if n<max(min_inliers,.22*len(cur_xy)):
        return None
    u,v=cur_xy[valid].T
    grid=np.floor(u*4/w).astype(int)+4*np.floor(v*3/h).astype(int)
    if len(np.unique(grid))<5:
        return None
    if planar_guard:
        support = homography_support(old_xy, cur_xy)
        if stats is not None:
            stats['homography_tests'] += 1
            stats['homography_rejections'] += int(support >= .75)
        if support >= .75:
            return None
    return (R.T, -R.T @ t[:,0]) if direction else R.T


class EpipolarStream(RobustStream):
    def __init__(self,model,*,fuse_direction=False,fast=False,planar_guard=False,**kwargs):
        super().__init__(model,refresh_on_failure=True,**kwargs)
        self.fuse_direction=fuse_direction
        self.fast=fast
        self.planar_guard=planar_guard
        if planar_guard:
            self.tracking_stats.update(homography_tests=0,homography_rejections=0)
        self.reported_center=None
        self.previous_gray=None
        self.previous_corners=None
        self.last_rotation=None
        self.stable_K=None
        self.last_center=None
        self.anchor_median_depth=None
        self.tracking_stats.update(epi_attempts=0,epi_fused=0,epi_rejected=0,epi_small_baseline=0,epi_translation_fused=0)

    def anchor_update(self,img,pred):
        super().anchor_update(img,pred)
        z=self.anchor['depth'][::12,::12]
        self.anchor_median_depth=float(z.median())

    @torch.inference_mode()
    def online(self,frame,*,persistent=True):
        pred=super().online(frame,persistent=persistent)
        if pred is None:
            return pred
        dev=self.output_device
        pose=tensor(pred['poses_c2w'][-1],dev)
        intrinsics=tensor(pred['intrinsics'][-1],dev).float().cpu().numpy()
        if self.stable_K is None:
            self.stable_K=intrinsics.copy()
        else:
            self.stable_K=.9*self.stable_K+.1*intrinsics
        # A network keyframe or a visual reanchor already converted the RGB and selected corners.
        current_gray=self.anchor['gray'] if persistent else grayscale(self.model.prepare(frame))
        new_corners=self.anchor['corners'] if persistent else None
        pose_np=pose.cpu().numpy()
        center=pose_np[:3,3].copy()
        output_center=center
        raw=Rotation.from_matrix(pose_np[:3,:3])
        motion=float(np.linalg.norm(center-self.last_center)) if self.last_center is not None else 0.
        if self.last_rotation is not None and motion<.01*self.anchor_median_depth:
            self.tracking_stats['epi_small_baseline']+=1
        elif self.last_rotation is not None:
            self.tracking_stats['epi_attempts']+=1
            try:
                relative=relative_pose(self.previous_gray,current_gray,self.stable_K,self.previous_corners,direction=self.fuse_direction,fast=self.fast,
                                       planar_guard=self.planar_guard,stats=self.tracking_stats)
            except cv2.error:
                relative=None
            if relative is None:
                self.tracking_stats['epi_rejected']+=1
            else:
                self.tracking_stats['epi_fused']+=1
                if self.fuse_direction:
                    relative,step_direction=relative
                    estimate=self.reported_center+self.last_rotation.apply(step_direction)*motion
                    output_center=.75*estimate+.25*center
                    self.tracking_stats['epi_translation_fused']+=1
                propagated=self.last_rotation*Rotation.from_matrix(relative)
                raw=raw*Rotation.from_rotvec(.75*(raw.inv()*propagated).as_rotvec())
                corrected=tensor(pred['poses_c2w'],dev).clone()
                encoding=tensor(pred['pose_enc'],dev).clone()
                corrected[-1,:3,:3]=tensor(raw.as_matrix(),dev).to(corrected.dtype)
                encoding[-1,3:7]=tensor(raw.as_quat(),dev).to(encoding.dtype)
                if self.fuse_direction:
                    corrected[-1,:3,3]=tensor(output_center,dev).to(corrected.dtype)
                    encoding[-1,:3]=corrected[-1,:3,3]
                pred['poses_c2w']=corrected.numpy() if dev.type=='cpu' else corrected
                pred['pose_enc']=encoding.numpy() if dev.type=='cpu' else encoding
        self.last_rotation=raw
        self.last_center=center
        self.reported_center=output_center
        self.previous_gray=current_gray
        self.previous_corners=new_corners
        return pred


def install(model,variant):
    if variant not in ('consensus','direction','fast_direction','planar_guard'):
        raise ValueError(variant)
    cv2.setNumThreads(2)
    def create(instance,**kwargs):
        if instance._stream is not None:
            raise RuntimeError('Close the active stream first')
        instance._stream=EpipolarStream(instance,fuse_direction=variant!='consensus',
                                       fast=variant in ('fast_direction','planar_guard'),planar_guard=variant=='planar_guard',**kwargs)
        return instance._stream
    model.create_stream=MethodType(create,model)
    return model
