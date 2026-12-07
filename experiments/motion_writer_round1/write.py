"""Publish approximate history from a tracked camera without evaluating the neural backbone."""
from pathlib import Path
import sys
import cv2
import numpy as np
import torch
import triton
import triton.language as tl
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'evaluation/lingbot2_target_speed'))
from tracking import grayscale, splat

@triton.jit
def _copy_pages(pointers, index, angles, src_page, dst_page, BLOCK:tl.constexpr,
                WIDTH:tl.constexpr, PATCHES:tl.constexpr):
    # Each program transports one patch & bank across a complete layer's heads.
    patch=tl.program_id(0)
    layer=tl.program_id(1)
    bank=tl.program_id(2)
    addr=tl.load(pointers+layer).to(tl.pointer_type(tl.bfloat16))
    ix=tl.load(index+patch)
    j=tl.arange(0,BLOCK)
    base=addr+((src_page*2+bank)*PATCHES+ix)*WIDTH
    x=tl.load(base+j).to(tl.float32)
    if bank==0:
        other=tl.load(base+(j^1))
        co=tl.load(angles+(patch*32+((j%64)//2))*2)
        si=tl.load(angles+(patch*32+((j%64)//2))*2+1)
        x=x.to(tl.float32)*co+tl.where(j%2==0,-si,si)*other.to(tl.float32)
    tl.store(addr+((dst_page*2+bank)*PATCHES+patch)*WIDTH+j,x)

def attempt(ss,frame):
    """Tracking only; let caller make exactly one native pass on any failure."""
    a=ss.anchor;img=ss.model.prepare(frame)
    try: T=ss.estimate(a['gray'],grayscale(img),a['corners'],a['xyz'],a['k'])
    except cv2.error:T=None
    if T is None:return None
    dev=frame.device;D=torch.as_tensor(T,device=dev)
    d,c,coverage=splat(a['point'],a['conf'],a['K'],*img.shape[-2:],D,a['depth'])
    if coverage<.8:return None
    pose=a['c2w']@np.linalg.inv(T)
    enc=a['pose_enc'].clone()
    enc[:7]=torch.as_tensor(np.r_[pose[:3,3],Rotation.from_matrix(pose[:3,:3]).as_quat()],device=dev)
    return dict(poses_c2w=torch.as_tensor(pose,device=dev)[None],pose_enc=enc[None],
                intrinsics=a['K'][None].clone(),depth=d.reshape(a['depth_shape']),
                depth_conf=c.reshape(a['conf_shape']))

def twist(first,last):
    relative=np.linalg.solve(first,last)
    return np.r_[relative[:3,3],Rotation.from_matrix(relative[:3,:3]).as_rotvec()]

class Writer:
    def __init__(self,s,mode):
        self.s=s; self.mode=mode
        self.prev=None;self.cur=None;self.pointers=None;self.uv=None
        self.phases={}
    def phase(self,t):
        if t not in self.phases:
            self.phases[t]=self.s.model._native.aggregator.rope3d(1,18,32,5,device=self.s.model.device,
                      f_start=t,f_end=t+1).reshape(581,32).to(torch.complex64)
            for k in tuple(self.phases):
                if k<t-5:self.phases.pop(k)
        return self.phases[t]
    def remember(self,p):
        s=self.s;pool=s._paged;dev=s.model.device
        if self.pointers is None:
            self.pointers=torch.tensor([v.data_ptr() for v in pool.pool],device=dev,dtype=torch.int64)
            yy,xx=torch.meshgrid(torch.arange(8,288,16,device=dev),torch.arange(8,512,16,device=dev),indexing='ij')
            self.uv=torch.stack([xx.flatten(),yy.flatten(),torch.ones_like(xx.flatten())],1).float()
            self.grid=torch.arange(576,device=dev)
        idx=pool.count-1
        self.prev,self.cur=self.cur,dict(t=idx,page=dict(pool.active)[idx],K=p['intrinsics'][-1].reshape(3,3).clone(),
                          pose=p['poses_c2w'][-1].reshape(4,4).float().cpu().numpy().copy(),
                          bank=[{key:v[:,:,-1:].clone() for key,v in b.items()} for b in s._camera] if self.mode in ('motion','specialmotion') else None)
    def correspond(self,p):
        old=self.cur;dev=self.s.model.device;K=p['intrinsics'][-1].reshape(3,3)
        d=p['depth'][-1].reshape(288,512)[8::16,8::16].flatten()
        c=p['depth_conf'][-1].reshape(288,512)[8::16,8::16].flatten()
        T=torch.as_tensor(np.linalg.inv(old['pose']),device=dev)@p['poses_c2w'][-1].reshape(4,4).float()
        xy=self.uv[:,:2];rays=torch.cat(((xy-K[:2,2])/K.diag()[:2],self.uv[:,2:]),1)
        xyz=(rays*d[:,None])@T[:3,:3].T+T[:3,3];uv=xyz@old['K'].T
        pix=uv[:,:2]/uv[:,2:].clamp_min(1e-6)
        x,y=(pix/16).floor().long().unbind(1)
        ok=(x>=0)&(x<32)&(y>=0)&(y<18)&(xyz[:,2]>0)&(c>0)
        return torch.where(ok,y*32+x,self.grid)
    def sp_addresses(self,t):
        idx=torch.arange(5,device=self.s.model.device)+t*5
        return self.s._paged.patch_pages+idx//576,idx%576
    def publish(self,p,*,patch_indices=None):
        ss=self.s;pool=ss._paged;old=self.cur
        assert pool.count==ss._count and old and pool.pending is None
        if self.mode=='skip':return
        t=pool.count;src=old['t'];dst=pool.free[-1];dev=ss.model.device
        hide=self.mode in ('special','specialmotion')
        ids=patch_indices if patch_indices is not None else (self.grid if self.mode=='echo' or hide else self.correspond(p))
        raw=self.phase(t);past=self.phase(src)
        if not hide:
            phase=(raw[5:]*past[5:][ids].conj()).contiguous()
            _copy_pages[(576,24,2)](self.pointers,ids,torch.view_as_real(phase),old['page'],dst,1024,1024,576)
        ap,ao=self.sp_addresses(src);bp,bo=self.sp_addresses(t)
        rot=raw[:5]*past[:5].conj()
        extrap=self.mode in ('motion','specialmotion') and self.prev is not None
        g=0.
        if extrap:
            # Same world-coordinate tangent for the two increments; balance angular and translation terms.
            P0,P1=self.prev['pose'],old['pose']
            P2=p['poses_c2w'][-1].reshape(4,4).float().cpu().numpy()
            u=twist(P1,P0);v=twist(P1,P2)
            gains=[-float(u[k]@v[k])/float(u[k]@u[k]) for k in (slice(0,3),slice(3,6)) if float(u[k]@u[k])>1e-7]
            g=float(np.clip(np.median(gains),0.,.8)) if gains else 0.
            prevp,prevo=self.sp_addresses(self.prev['t'])
            rotation_previous=raw[:5]*self.phase(self.prev['t'])[:5].conj()
        for a in pool.pool:
            val=a[ap,1,ao];ky=a[ap,0,ao]
            key=torch.view_as_complex(ky.float().reshape(5,16,32,2))*rot[:,None]
            if extrap:
                lastk=torch.view_as_complex(a[prevp,0,prevo].float().reshape(5,16,32,2))*rotation_previous[:,None]
                key=key+g*(key-lastk)
                val=val.float()+g*(val.float()-a[prevp,1,prevo].float())
            a[bp,0,bo]=torch.view_as_real(key).flatten(-2).to(pool.dtype)
            a[bp,1,bo]=val.to(pool.dtype)
        banks=[]
        for b,k in enumerate(ss._camera):
            new={}
            for name,v in k.items():
                tail=v[:,:,-1:]
                if extrap:
                    latest=old['bank'][b][name];tail=latest+g*(latest-self.prev['bank'][b][name])
                new[name]=torch.cat([v,tail],2)
            banks.append(new)
        # Patch data are in the free page and special tail. Publish all banks atomically.
        if hide:
            pool.count+=1
        else:
            pool.pending={'page':dst,'written':set(range(pool.layers))}
            pool.commit()
        ss._count+=1;ss._camera=banks
