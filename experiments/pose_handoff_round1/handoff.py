"""Emit a corrected pose while preserving the native memory and tracking depth coordinate system."""
from pathlib import Path
import sys
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/motion_writer_round1'))
from write import attempt
from robust import estimate
from replay import mix

def register(stream):
    def envelope(a,b,c,d,k):
        answer=estimate(a,b,c,d,k,return_inliers=True)
        if answer is None:return None
        T,ids,uv=answer
        stream.bridge_points=(T,d[ids],k,uv)
        return T
    stream.estimate=envelope

def confidence(points):
    """PnP normal matrix in current camera tangent, using median scene depth as unit."""
    T,xyz,K,observed=points
    xyz=xyz@T[:3,:3].T+T[:3,3];z=xyz[:,2];x,y=xyz[:,:2].T/z
    depth=max(np.median(z),1.e-6); inv=depth/z;zero=np.zeros_like(z)
    jx=np.stack([inv,zero,-x*inv,-x*y,1+x*x,-y],axis=1)*K[0,0]
    jy=np.stack([zero,inv,-y*inv,-1-y*y,x*y,x],axis=1)*K[1,1]
    predicts=np.stack([K[0,0]*x+K[0,2],K[1,1]*y+K[1,2]],1)
    w=np.minimum(1,1.5/np.maximum(np.linalg.norm(predicts-observed,axis=1),1.e-6))[:,None]
    H=(jx.T@(w*jx)+jy.T@(w*jy))/sum(w)[0]
    return depth,H
def adjust(bridge,native,scheme,points,head=None):
    if scheme=='full':return native
    if scheme.startswith('scalar_') and scheme!='scalar_info':return mix(bridge,native,float(scheme.split('_')[1]))
    inv=np.linalg.solve(bridge,native);z,H=confidence(points)
    if scheme in ('head','head_lag','head_only'):
        ev,V=np.linalg.eigh(H)
        E=(V*(1/np.sqrt(np.maximum(ev,np.max(ev)*1.e-5))))@V.T
        E=.25*np.eye(6)+.75*E/(np.trace(E)/6)
        if scheme=='head_only':E=np.eye(6)
        N=np.eye(6)
        if head is not None:
            # Late decoder differences are a measurable direction of uncertainty.
            # Normalize the trace to compare the directional structure at fixed overall gain.
            raw=head[-3:]
            R=Rotation.from_quat(raw[:,3:7]).as_matrix()
            DT=np.diff(raw[:,:3],axis=0)@native[:3,:3]/z
            DR=np.stack([Rotation.from_matrix(native[:3,:3].T@R[j+1]@R[j].T@native[:3,:3]).as_rotvec() for j in range(2)])
            steps=np.c_[DT,DR]
            D=steps.T@steps
            if np.trace(D)>1.e-12:N=.5*np.eye(6)+.5*D/(np.trace(D)/6)
        P=np.linalg.solve((E+N).T,E.T).T
    elif scheme=='axes':
        # fixed-direction control suppressing high parallax axes only;
        # camera z motion and roll are commonly less constrained.
        weights=np.array([.35,.35,.65,.35,.35,.65])
        P=np.diag(weights)
    else:
        ev,V=np.linalg.eigh(H);med=max(np.median(ev),1.e-8)
        if scheme=='reverse':ev=ev[::-1]
        gain=np.clip(1/(1+np.sqrt(np.maximum(ev,1.e-9)/med)),.15,.85)
        if scheme=='scalar_info':gain[:]=np.mean(gain)
        P=(V*gain)@V.T
    raw=np.r_[inv[:3,3]/z,Rotation.from_matrix(inv[:3,:3]).as_rotvec()]
    val=P@raw;B=np.eye(4)
    B[:3,:3]=Rotation.from_rotvec(val[3:]).as_matrix();B[:3,3]=z*val[:3]
    return bridge@B
