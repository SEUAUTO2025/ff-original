"""Reproject an exact keyframe's transformer-stage transition onto visible rays before a cheap neural read."""
from dataclasses import dataclass
from types import MethodType

import torch
from torch.nn import functional as F

import differential
from region_policy import predict_pose


def centers(hw,device):
    h,w=hw
    y,x=torch.meshgrid((torch.arange(h,device=device)+.5)/h,
                       (torch.arange(w,device=device)+.5)/w,indexing='ij')
    return torch.stack((x,y),dim=0).flatten(1)


def points(uv,z,k):
    return torch.cat(((uv-k[2:,None])/k[:2,None],torch.ones_like(uv[:1])),dim=0)*z.flatten()


def transform(x,src,dst):
    return dst[:3,:3].T@(src[:3,:3]@x+(src[:3,3]-dst[:3,3])[:,None])


def project(x,k):
    return k[:2,None]*x[:2]/x[2:].clamp_min(1e-8)+k[2:,None]


@dataclass
class View:
    depth: torch.Tensor
    pose: torch.Tensor
    k: torch.Tensor
    xyz: torch.Tensor


class CameraRoute:
    def __init__(self,hw,public,device,direction):
        self.hw,self.public,self.direction=hw,public,direction
        self.uv=centers(hw,device)
        self.fine_uv=centers(tuple(2*x for x in hw),device)
        self.previous=self.last=self.key=None
        self.totals=torch.zeros(3,device=device)
        self.reads=0

    def observe(self,pred,persistent):
        if pred is None:return
        H,W=self.public
        h,w=self.hw
        device=self.uv.device
        def get(name):return torch.as_tensor(pred[name],device=device).float()
        poses=get('poses_c2w').reshape(-1,4,4)
        self.previous=poses[-2].clone() if len(poses)>1 else (self.last.pose if self.last is not None else poses[-1].clone())
        pose=poses[-1].clone()
        K=get('intrinsics').reshape(-1,3,3)[-1]
        # Unit image coordinates use align_corners=False pixel centers.
        k=torch.stack((K[0,0]/W,K[1,1]/H,(K[0,2]+.5)/W,(K[1,2]+.5)/H))
        depth=F.interpolate(get('depth').reshape(-1,H,W)[-1:][None],size=(2*h,2*w),
                            mode='bilinear',align_corners=False)
        self.last=View(depth,pose,k,points(self.fine_uv,depth,k))
        if persistent:self.key=self.last

    def propose(self):
        h,w=self.hw
        last,key=self.last,self.key
        forecast=predict_pose(self.previous,last.pose,1.)
        # Rasterize the previous neural surface into the forecast camera. Taking the
        # nearest Z among four sub-patch rays gives each observed target cell a visible surface.
        projected=transform(last.xyz,last.pose,forecast)
        pos=project(projected,last.k)
        ix=(pos[0]*w).floor().long()
        iy=(pos[1]*h).floor().long()
        z=projected[2]
        inside=(ix>=0)&(ix<w)&(iy>=0)&(iy<h)&(z>1e-6)&z.isfinite()
        n=h*w
        zbuf=z.new_full((n+1,),float('inf'))
        zbuf.scatter_reduce_(0,torch.where(inside,ix+iy*w,n),z,'amin',include_self=True)
        current=zbuf[:n]
        seen=current.isfinite()
        xyz=points(self.uv,torch.where(seen,current,1.),last.k)
        key_xyz=transform(xyz,forecast,key.pose)
        old=project(key_xyz,key.k)
        # Sample key depth separately to reject occlusions and inconsistent surfaces.
        query_grid=(2*old.T-1).reshape(1,h,w,2)
        stored=F.grid_sample(key.depth,query_grid,mode='bilinear',padding_mode='border',
                             align_corners=False).reshape(-1)
        valid=seen&(key_xyz[2]>1e-6)&(stored>1e-6)&((stored-key_xyz[2]).abs()<=.15*stored)
        motion=old-self.uv
        uv=self.uv+self.direction*motion
        # Exclude rays that would need extrapolation of either the real or the counterfactual key patch field.
        for xy in (old,uv):
            valid=valid&(xy[0]>=(.5/w-1e-6))&(xy[0]<=(1-.5/w+1e-6))
            valid=valid&(xy[1]>=(.5/h-1e-6))&(xy[1]<=(1-.5/h+1e-6))
        amount=torch.sqrt((motion[0]*w).square()+(motion[1]*h).square())
        self.totals+=torch.stack((valid.sum(),torch.where(valid,amount,0.).sum(),
                                  torch.where(valid,amount>=.25,False).sum()))
        self.reads+=1
        # Invalid cells take the separately fitted absolute patch prediction.
        uv=torch.where(valid[None],uv,self.uv)
        return (2*uv.T-1).reshape(1,h,w,2),valid

    def copy(self):
        count,motion,moved=self.totals.cpu().tolist()
        return dict(routed_reads=self.reads,valid_fraction=count/max(1,self.reads*self.uv.shape[-1]),
                    mean_displacement_in_patches=motion/max(1,count),fraction_valid_moving_quarter_patch=moved/max(1,count))


class SurfaceTransition(differential.Differential):
    def __init__(self,schedule,weights,absolute,hw):
        super().__init__(schedule,'temporal',weights)
        self.absolute=absolute
        self.hw=hw
        self.route=None

    def finish(self,layer,y):
        if layer not in self.ends:return
        start=self.ends[layer]
        x=self.entries.pop(start)
        delta=(y[:,-1:]-x).contiguous()
        design=differential.design_all_roles(x)
        h,w=self.hw
        dense=torch.cat((x[0,0,5:,::4].float(),delta[0,0,5:].float()),-1).T.reshape(1,-1,h,w).contiguous()
        self.anchors[start]=design[...,:5,:].clone(),delta[...,:5,:].clone(),dense

    def predict(self,layer,x):
        if layer not in self.starts:return x
        grid,valid=self.route
        special,offset,texture=self.anchors[layer]
        design=differential.design_all_roles(x)
        temporal=self.weights[layer]
        ds=design[...,:5,:]-special
        transformed=[]
        for where,(a,b) in zip((slice(0,1),slice(1,5)),temporal[:2]):
            transformed.append((ds[...,where,:].to(a.dtype)@a)@b)
        special_out=x[...,:5,:]+torch.cat(transformed,-2).to(x.dtype)+offset

        sample=F.grid_sample(texture,grid,mode='bilinear',padding_mode='border',align_corners=False)[0].flatten(1).T
        # The shared camera/register/scene-mean input is expressed in its original
        # reference view, maintaining the relative calibration used by both role regressors.
        compact=design[...,5:,:256]-sample[:,:256]
        shared=design[...,5:,256:]-special[...,:1,256:]
        ray_input=torch.cat((compact,shared),-1)
        a,b=temporal[2]
        relative=x[...,5:,:]+((ray_input.to(a.dtype)@a)@b).to(x.dtype)+sample[:,256:].to(x.dtype)
        a,b=self.absolute[layer]
        absolute=x[...,5:,:]+((design[...,5:,:].to(a.dtype)@a)@b).to(x.dtype)
        return torch.cat((special_out,torch.where(valid[:,None],relative,absolute)),-2)


def install(model,name):
    mode,schedule,width=name.split('_')
    if mode not in ('warp','identity','wrong') or schedule!='two' or width!='448':
        raise ValueError(name)
    differential.install(model,'temporal_two_448')
    gaps=differential.SCHEDULES[schedule]
    maps=torch.load(differential.DEFAULT_MAP,weights_only=True,map_location='cpu')
    absolute={a:tuple(t.to(model.device,dtype=torch.bfloat16) for t in maps[a,b,'patch','absolute']) for a,b in gaps}
    initial=model.create_stream
    def create(owner,**kw):
        stream=initial(**kw)
        hw=tuple(x//16 for x in stream.low_hw)
        route=CameraRoute(hw,stream.high_hw,owner.device,{'warp':1.,'identity':0.,'wrong':-1.}[mode])
        tr=SurfaceTransition(gaps,stream.stage_transfer.weights,absolute,hw)
        stream.stage_transfer=tr
        stream.tracking_stats=route
        online=stream._online
        def step(frame,*,persistent):
            if not persistent:tr.route=route.propose()
            pred=online(frame,persistent=persistent)
            route.observe(pred,persistent)
            return pred
        stream._online=step
        return stream
    model.create_stream=MethodType(create,model)
    return model
