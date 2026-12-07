"""Causal update of unrotated special-token and camera-head writes from RGB and motion."""
from pathlib import Path
import json
import numpy as np
import torch
import triton
import triton.language as tl
from write import Writer, twist, _copy_pages

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/write_value_round1/learned'
D_SP=24*2*5*1024

@triton.jit
def _canonical(pointers, phase, state, t, PATCH_PAGES:tl.constexpr, READ:tl.constexpr, B:tl.constexpr):
    layer=tl.program_id(0);bank=tl.program_id(1);j=tl.program_id(2)
    vector=tl.arange(0,B)
    addr=tl.load(pointers+layer).to(tl.pointer_type(tl.bfloat16))
    slot=t*5+j
    cache=((PATCH_PAGES+slot//576)*2*576+bank*576+slot%576)*B
    dst=((layer*2+bank)*5+j)*B
    if READ:
        x=tl.load(addr+cache+vector).to(tl.float32)
    else:
        x=tl.load(state+dst+vector).to(tl.float32)
    if bank==0:
        if READ:
            other=tl.load(addr+cache+(vector^1)).to(tl.float32)
        else:
            other=tl.load(state+dst+(vector^1)).to(tl.float32)
        a=(j*32+(vector%64)//2)*2
        co=tl.load(phase+a);si=tl.load(phase+a+1)
        if READ:si=-si
        x=x*co+tl.where(vector%2==0,-si,si)*other
    if READ:tl.store(state+dst+vector,x)
    else:tl.store(addr+cache+vector,x)

def thumbnail(fr):
    a=fr.reshape(-1,3,288,512)[-1,:,4::8,4::8].float().cpu().numpy()
    return .299*a[0]+.587*a[1]+.114*a[2]

def pose_info(p,fr):
    pose=p['poses_c2w'][-1].reshape(4,4).float().cpu().numpy().copy()
    ds=p['depth'][-1].reshape(288,512)[8::16,8::16].float().cpu().numpy()
    return pose,max(1e-7,float(np.median(ds))),thumbnail(fr)

def features(old,pose,thumb,t):
    six=twist(old['pose'],pose);six[:3]/=old['scale']
    lag=float(t-old['t'])
    phi=np.r_[[lag,lag/(1.+old['t'])**.5],six,np.abs(six),np.linalg.norm(six[:3]),np.linalg.norm(six[3:])]
    diff=thumb-old['thumb']; avg=lambda arr:arr.reshape(3,12,4,16).mean(axis=(1,3)).flatten()
    return np.r_[phi,avg(diff),avg(np.abs(diff))].astype(np.float32)

def state_snapshot(w):
    ss=w.s;t=ss._count-1; pool=ss._paged;dev=ss.model.device
    sp=torch.empty(D_SP,device=dev,dtype=torch.float32)
    _canonical[(24,2,5)](w.pointers,torch.view_as_real(w.phase(t)[:5]).contiguous(),sp,t,pool.patch_pages,True,1024)
    banks=[v[:,:,-1:].reshape(-1).float() for b in ss._camera for v in b.values()]
    return torch.cat([sp]+banks)

def gain(prev,donor,pose):
    if prev is None:return 0.
    u=twist(donor['pose'],prev['pose']);v=twist(donor['pose'],pose)
    vals=[-float(u[j]@v[j])/float(u[j]@u[j]) for j in (slice(0,3),slice(3,6)) if float(u[j]@u[j])>1e-7]
    return float(np.clip(np.median(vals),0.,.8)) if vals else 0.

class CameraInput:
    """Keep only the final camera token presented to the native camera head."""
    def __init__(self, model):
        self.latest=None
        def capture(module,args):
            self.latest=args[0][:,-1:,0:1].detach().clone().reshape(-1)
        self.handle=model._native.camera_head.register_forward_pre_hook(capture)

    def close(self):
        self.handle.remove()


class LearnedWriter(Writer):
    def __init__(self,s,variant='appearance',folder=OUT,head_mode=None):
        super().__init__(s,'project')
        self.variant=variant;self.frame=None;self.prev_donor=None;self.donor=None
        self.head_mode=head_mode;self.head_input=CameraInput(s.model) if head_mode else None
        self.donor_s=None;self.prev_s=None
        with np.load(folder/'fit.npz') as z:
            weights=z[variant+'_W']
            if head_mode is None:weights=weights[:,:-2048].copy()
            self.w=torch.from_numpy(weights).to(s.model.device)
            self.sd=z[variant+'_scale'].copy()
            self.alpha=float(z[variant+'_velocity'])
        self.w=self.w.float()

    def close(self):
        if self.head_input:self.head_input.close()

    def remember(self,p):
        super().remember(p)
        pose,scale,thumb=pose_info(p,self.frame)
        self.prev_donor,self.donor=self.donor,dict(t=self.s._count-1,pose=pose,scale=scale,thumb=thumb)
        snapshot=state_snapshot(self)
        if self.head_input:snapshot=torch.cat((snapshot,self.head_input.latest.float()))
        self.prev_s,self.donor_s=self.donor_s,snapshot

    def publish(self,p):
        ss=self.s;pool=ss._paged;dev=ss.model.device
        old=self.cur;t=pool.count;src=old['t'];dst=pool.free[-1]
        assert old and pool.pending is None and t==ss._count
        ids=self.correspond(p);raw=self.phase(t);past=self.phase(src)
        phase=(raw[5:]*past[5:][ids].conj()).contiguous()
        _copy_pages[(576,24,2)](self.pointers,ids,torch.view_as_real(phase),old['page'],dst,1024,1024,576)
        pose=p['poses_c2w'][-1].reshape(4,4).float().cpu().numpy();thumb=thumbnail(self.frame)
        x=features(self.donor,pose,thumb,t)[:len(self.sd)]/self.sd
        feat=torch.from_numpy(np.clip(x,-5.,5.).astype(np.float32)).to(dev)
        state=torch.addmv(self.donor_s,self.w.T,feat)
        if self.alpha and self.prev_s is not None:
            state.add_(self.donor_s-self.prev_s,alpha=self.alpha*gain(self.prev_donor,self.donor,pose))
        _canonical[(24,2,5)](self.pointers,torch.view_as_real(raw[:5]).contiguous(),state,t,pool.patch_pages,False,1024)
        if self.head_mode:
            cam=self.donor_s[-2048:] if self.head_mode=='copy' else state[-2048:]
            # The emitted matched prediction stays fixed; only future camera memory sees this update.
            with torch.autocast('cuda',enabled=False):
                _,banks=ss.model._native.camera_head(cam.reshape(1,1,1,2048).float(),ss._camera)
        else:
            banks=[];offset=D_SP
            for bank in ss._camera:
                new={}
                for name,v in bank.items():
                    last=v[:,:,-1:];end=offset+last.numel()
                    value=state[offset:end].view(last.shape).to(v.dtype)
                    new[name]=torch.cat((v,value),dim=2);offset=end
                banks.append(new)
            assert offset==state.numel()
        pool.pending={'page':dst,'written':set(range(pool.layers))}
        pool.commit();ss._count+=1;ss._camera=banks
