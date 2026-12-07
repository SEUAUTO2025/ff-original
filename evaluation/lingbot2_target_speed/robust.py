"""Select geometric updates by absolute consensus, spatial diversity and robust reprojection error."""
from types import MethodType
import cv2
import numpy as np
from tracking import TrackingStream

def estimate(old, current, corners, points, K, *, return_inliers=False):
    if corners is None or len(corners)<24:return None
    tracks,status,err=cv2.calcOpticalFlowPyrLK(old,current,corners,None,winSize=(21,21),maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,18,.02))
    if tracks is None:return None
    uv=tracks.reshape(-1,2)
    h,w=current.shape
    keep=(status.ravel()!=0)&np.isfinite(uv).all(axis=1)&(err.ravel()<32)&(uv[:,0]>1)&(uv[:,0]<w-2)&(uv[:,1]>1)&(uv[:,1]<h-2)
    if keep.sum()<24:return None
    xyz=np.ascontiguousarray(points[keep]);u=np.ascontiguousarray(uv[keep])
    ok,r,t,idx=cv2.solvePnPRansac(xyz,u,K,None,iterationsCount=120,reprojectionError=3.,confidence=.995,flags=cv2.SOLVEPNP_AP3P)
    if not ok or idx is None or len(idx)<24 or len(idx)<.25*len(xyz):return None
    m=idx.ravel()
    cells=(u[m,0]*4/w).astype(int)+4*(u[m,1]*3/h).astype(int)
    if len(np.unique(cells))<4:return None
    r,t=cv2.solvePnPRefineLM(xyz[m],u[m],K,None,r,t)
    fit=cv2.projectPoints(xyz[m],r,t,K,None)[0].reshape(-1,2)
    if not np.isfinite(fit).all() or np.median(np.linalg.norm(fit-u[m],axis=1))>1.75:return None
    R=cv2.Rodrigues(r)[0]
    if np.mean((xyz[m]@R.T+t.ravel())[:,2]>0)<.95:return None
    T=np.eye(4,dtype=np.float32);T[:3,:3]=R;T[:3,3]=t.ravel()
    if return_inliers:
        return T, np.flatnonzero(keep)[m], u[m]
    return T

class RobustStream(TrackingStream):
    estimate=staticmethod(estimate)

def install(model,variant):
    if variant not in ('direct','refresh'):raise ValueError(variant)
    cv2.setNumThreads(2)
    def create(owner,**kw):
        if owner._stream is not None:raise RuntimeError('active stream')
        owner._stream=RobustStream(owner,refresh_on_failure=variant=='refresh',**kw)
        return owner._stream
    model.create_stream=MethodType(create,model)
