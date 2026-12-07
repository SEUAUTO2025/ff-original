"""Refine a native refresh in observable directions using its already-built track reference.
Ordinary frames and history see the pristine native pose/depth. No dense warp for this update.
"""
import cv2,numpy as np
from scipy.spatial.transform import Rotation
def refine(old,new,world_anchor,native,mode='directional',cap=112):
    if old['corners'] is None:return native,False
    src=old['corners'].reshape(-1,2);xyz=old['xyz'];K=new['k'];h,w=new['gray'].shape
    # Feature detector already enforces a minimum pixel spacing. Preserve strength ordering in each cell.
    cell=np.minimum((src[:,1]*3/h).astype(int),2)*4+np.minimum((src[:,0]*4/w).astype(int),3)
    count=np.zeros(12,dtype=int);ix=[]
    for j,k in enumerate(cell):
        if count[k]<(cap+11)//12:ix.append(j);count[k]+=1
    xyz=np.asarray(xyz[ix],dtype=float);u=src[ix]
    P=np.linalg.solve(native,world_anchor).astype(float);pc=xyz@P[:3,:3].T+P[:3,3];z=pc[:,2]
    if len(z)<24:return native,False
    uv=pc[:,:2]/np.maximum(z[:,None],1.e-6)*K.diagonal()[:2]+K[:2,2]
    ok=(z>0)&(uv[:,0]>4)&(uv[:,0]<w-5)&(uv[:,1]>4)&(uv[:,1]<h-5)&(np.linalg.norm(uv-u,axis=1)<90)
    if ok.sum()<24:return native,False
    uv=uv[ok];u=u[ok];xyz=xyz[ok];pc=pc[ok]
    end,st,e=cv2.calcOpticalFlowPyrLK(old['gray'],new['gray'],np.ascontiguousarray(u[:,None],dtype='f'),np.ascontiguousarray(uv[:,None],dtype='f'),winSize=(13,13),maxLevel=1,criteria=(3,12,.02),flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    if end is None:return native,False
    d=end.reshape(-1,2)-uv
    good=(st[:,0]>0)&(e[:,0]<32)&np.isfinite(d).all(1)&(np.linalg.norm(d,axis=1)<12)
    if good.sum()<24:return native,False
    pc,d=pc[good],d[good];z=pc[:,2];x,y=pc[:,:2].T/z;scale=np.median(z);iz=scale/z;zero=np.zeros_like(x)
    jx=np.stack([iz,zero,-x*iz,-x*y,1+x*x,-y],1)*K[0,0]
    jy=np.stack([zero,iz,-y*iz,-1-y*y,x*y,x],1)*K[1,1]
    G=np.zeros((6,6));b=np.zeros(6);step=np.zeros(6)
    for i in range(2):
        err=np.linalg.norm(d-np.stack([jx@step,jy@step],axis=1),axis=1)
        weights=np.minimum(1.,2./np.maximum(err,1.e-6))
        G=jx.T@(weights[:,None]*jx)+jy.T@(weights[:,None]*jy)
        b=jx.T@(weights*d[:,0])+jy.T@(weights*d[:,1])
        reg=max(np.median(np.linalg.eigvalsh(G)),1.e-5)
        if mode=='half':step=.5*np.linalg.solve(G+1.e-4*reg*np.eye(6),b)
        elif mode=='swapped':
            ev,V=np.linalg.eigh(G)
            inv=(V*(1./np.maximum(ev,reg*1.e-4)))@V.T
            weights=ev[::-1]/(ev[::-1]+reg)
            step=(V*weights)@V.T@inv@b
        else:step=np.linalg.solve(G+reg*np.eye(6),b)
    if not np.isfinite(step).all() or np.linalg.norm(step[3:])>.20 or np.linalg.norm(step[:3])>.15:return native,False
    R=Rotation.from_rotvec(step[3:]).as_matrix();P[:3,3]=R@P[:3,3]+scale*step[:3];P[:3,:3]=R@P[:3,:3]
    return world_anchor@np.linalg.inv(P),True
