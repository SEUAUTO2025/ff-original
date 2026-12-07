"""Camera-motion-conditioned span update pilot. NumPy CPU; one fit per backbone/span.

All camera matrices use a right/down/forward pinhole convention. T is the
homogeneous transform taking reference CAMERA coordinates to current CAMERA
coordinates, not the relative motion of the camera centre. Patches contain
spatial tokens only; never reproject register/camera tokens.
"""
from dataclasses import dataclass
import numpy as np


def _grid_depth(depth, grid, size):
    """Median of a 3x3 sample in the central half of each patch."""
    depth = np.asarray(depth).squeeze()
    if depth.ndim != 2:
        raise ValueError("depth must be a single 2D array of camera-z values")
    h, w = grid
    H, W = size
    dh, dw = depth.shape
    y, x = np.mgrid[:h, :w].astype(float)
    px, py = (x + .5) * W / w - .5, (y + .5) * H / h - .5
    stack = []
    for dy in [-.2, 0, .2]:
        for dx in [-.2, 0, .2]:
            ix = np.clip(np.rint((px+.5+dx*W/w)*dw/W-.5).astype(int), 0, dw-1)
            iy = np.clip(np.rint((py+.5+dy*H/h)*dh/H-.5).astype(int), 0, dh-1)
            z = depth[iy, ix]
            stack.append(np.where(np.isfinite(z) & (z > 1e-6), z, np.inf))
    zs = np.sort(np.stack(stack, axis=0), axis=0)
    n = np.isfinite(zs).sum(axis=0)
    z = np.take_along_axis(zs, ((n//2)[None]), axis=0)[0]
    return px, py, np.where(n > 0, z, 0.)


@dataclass
class WarpPlan:
    grid_hw: tuple
    mask: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    weight: np.ndarray

    def apply(self, ref_grid, fallback=None):
        """Normalized forward splat; unsupported targets use fallback or zero."""
        a = np.asarray(ref_grid)
        h,w = self.grid_hw
        if a.ndim not in (2,3) or int(np.prod(a.shape[:-1])) != h*w:
            raise ValueError("source should have (H,W,C) or (H*W,C) shape")
        x = a.reshape(h*w, -1)
        # One plan normally applies to both the entry and span update. CSR sums
        # occlusion-tested neighbours without materialising E-by-C gathers.
        if not hasattr(self,'_matrix'):
            from scipy.sparse import csr_matrix
            self._matrix=csr_matrix((self.weight,(self.dst,self.src)),shape=(h*w,h*w))
        out = self._matrix @ x.astype(np.float32,copy=False)
        if fallback is not None:
            missing = ~self.mask.ravel()
            out[missing] = np.broadcast_to(np.asarray(fallback).reshape(-1, x.shape[-1]), x.shape)[missing]
        return out.reshape(a.shape)


def warp_plan(depth_ref, K_ref, K_cur, T_cur_from_ref, grid_hw, depth_cur=None,
              image_hw=None, z_rel_tol=.12, z_abs_tol=.05, min_support=.20):
    """Warp ref patch centres to current grid with front-depth test and bilinear splat.

    image_hw is model-input (H,W), and K must be in that grid's pixel units.
    depth can have other resolutions ONLY if pixels represent the same crop/FOV.
    depth_cur is optional: it rejects projections whose predicted z disagrees
    with current measured z; missing current depth is rejected in that mode.
    """
    h,w = map(int, grid_hw)
    H,W = map(int, image_hw if image_hw is not None else np.asarray(depth_ref).squeeze().shape)
    px, py, z = _grid_depth(depth_ref,(h,w),(H,W))
    pix = np.stack((px.ravel(),py.ravel(),np.ones(h*w)))
    P = (np.linalg.inv(np.asarray(K_ref)[:3,:3]) @ pix) * z.ravel()
    T = np.asarray(T_cur_from_ref, dtype=np.float64).reshape(4,4)
    Y = T[:3,:3] @ P + T[:3,3,None]
    valid = (z.ravel() > 0) & np.all(np.isfinite(Y),axis=0) & (Y[2] > 1e-6)
    Y = Y[:,valid]
    inds = np.flatnonzero(valid)
    uvw = np.asarray(K_cur)[:3,:3] @ Y
    uv = uvw[:2] / uvw[2:3]
    uv[0] = (uv[0]+.5)*w/W-.5
    uv[1] = (uv[1]+.5)*h/H-.5
    base = np.floor(uv).astype(np.int64)
    frac = uv - base
    srcs, dsts, weights, zs = [], [], [], []
    for dy in (0,1):
        for dx in (0,1):
            u,v = base[0]+dx,base[1]+dy
            a = (frac[0] if dx else 1-frac[0])*(frac[1] if dy else 1-frac[1])
            keep = (a>1e-6)&(u>=0)&(u<w)&(v>=0)&(v<h)
            srcs.append(inds[keep]); dsts.append(v[keep]*w+u[keep]); weights.append(a[keep]); zs.append(Y[2,keep])
    src, dst, weight, dep = map(np.concatenate,(srcs,dsts,weights,zs))
    front = np.full(h*w,np.inf)
    np.minimum.at(front,dst,dep)
    ok = dep-front[dst] <= z_abs_tol+z_rel_tol*front[dst]
    if depth_cur is not None:
        _,_,current = _grid_depth(depth_cur,(h,w),(H,W))
        observed = current.ravel()[dst]
        ok &= (observed>0)&(np.abs(observed-dep) <= z_abs_tol+z_rel_tol*observed)
    src,dst,weight = src[ok],dst[ok],weight[ok]
    support = np.bincount(dst,weights=weight,minlength=h*w)
    mask = support >= min_support
    keep = mask[dst]
    return WarpPlan((h,w),mask.reshape(h,w),src[keep],dst[keep],(weight[keep]/support[dst[keep]]).astype(np.float32))


def normalized_twist(T_cur_from_ref, depth_scale):
    """SE(3) log(T) = (translation tangent / scene depth, rotation in radians)."""
    from scipy.spatial.transform import Rotation
    T = np.asarray(T_cur_from_ref, dtype=np.float64).reshape(4,4)
    if not np.isfinite(depth_scale) or depth_scale <= 0:
        raise ValueError("depth_scale must be positive, e.g. median reference camera z")
    omega = Rotation.from_matrix(T[:3,:3]).as_rotvec()
    x,y,z = omega
    A = np.array([[0,-z,y],[z,0,-x],[-y,x,0.]])
    theta = np.linalg.norm(omega)
    s = (1/12 + theta**2/720) if theta < 1e-4 else (1-(theta/2)/np.tan(theta/2))/theta**2
    rho = (np.eye(3)-.5*A+s*(A@A)) @ T[:3,3]
    return np.r_[rho/float(depth_scale),omega].astype(np.float32)


class MotionRegressor:
    """Shared correction + same-capacity pose or no-pose interaction, using ridge.

    base=[1,proj(reference update),proj(current entry - warped reference entry)].
    Both full heads add [1,proj(reference update)] outer a six-vector. For the
    pose head that six-vector is log(relative pose); for the generic head it
    consists of pooled current entry changes, without an explicit pose input.
    Fit only calibration pairs; each pair contributes at most sample_per_pair
    sampled pixels. Separately scale nonconstant design columns and center Y.
    """

    def __init__(self, channels, proj_dim=12, ridge=.02, sample_per_pair=96, seed=317):
        self.channels=int(channels)
        self.proj_dim=int(proj_dim)
        self.ridge=float(ridge)
        self.sample_per_pair=int(sample_per_pair)
        self.seed=seed
        self.rng=np.random.default_rng(seed)
        self.proj=self.rng.standard_normal((self.channels,self.proj_dim)).astype('f')/np.sqrt(np.float32(self.channels))
        self.pool_proj=self.rng.standard_normal((self.proj_dim,6)).astype('f')/np.sqrt(np.float32(self.proj_dim))
        self.stats={}
        self.coef={}
        self.pair_count=0

    def _project(self, warped_ref, entry_delta, mask=None):
        w=np.asarray(warped_ref).reshape(-1,self.channels).astype('f',copy=False)
        d=np.asarray(entry_delta).reshape(-1,self.channels).astype('f',copy=False)
        pw=w@self.proj
        pd=d@self.proj
        pool=pd if mask is None else pd[np.asarray(mask).reshape(-1)]
        context=pool.mean(0)@self.pool_proj if len(pool) else np.zeros(6,'f')
        return pw,pd,context

    @staticmethod
    def _design(w,d,context=None):
        ones=np.ones((len(w),1),'f')
        fields=[ones,w,d]
        if context is not None:
            fields.append((np.column_stack((ones,w))[:,:,None]*context[None,None,:]).reshape(len(w),-1))
        return np.column_stack(fields)

    def update(self, warped_ref, entry_delta, target_residual, mask, T_cur_from_ref, depth_scale, rng=None):
        """Accumulate one whole image pair. target_residual = actual update - warped_ref."""
        w,d,c=self._project(warped_ref,entry_delta)
        target=np.asarray(target_residual).reshape(-1,self.channels)
        ids=np.flatnonzero(np.asarray(mask,dtype=bool).ravel() & np.isfinite(target).all(axis=1))
        if ids.size==0: return 0
        if ids.size>self.sample_per_pair:
            ids=(rng or self.rng).choice(ids,self.sample_per_pair,replace=False)
        w,d=w[ids],d[ids]
        y=target[ids].astype('f',copy=False)
        twist=normalized_twist(T_cur_from_ref,depth_scale)
        for name,ctx in [('base',None),('generic',c),('motion',twist)]:
            a=self._design(w,d,ctx)
            if name not in self.stats:
                self.stats[name]=[np.zeros((a.shape[1],a.shape[1]),np.float64),np.zeros((a.shape[1],self.channels),np.float64)]
            self.stats[name][0] += a.T@a
            self.stats[name][1] += a.T@y
        self.pair_count+=1
        return ids.size

    def finalize(self):
        if not self.stats: raise ValueError("empty calibration: no pairs with visible geometry")
        for name,(xx,xy) in self.stats.items():
            n=xx[0,0]
            mean=xx[0,1:]/n
            mean_y=xy[0]/n
            cov=(xx[1:,1:]/n-np.outer(mean,mean))
            cross=(xy[1:]/n-np.outer(mean,mean_y))
            scale=np.maximum(np.diag(cov).clip(0.)**.5,1e-6)
            norm_cov=cov/(scale[:,None]*scale[None,:])
            beta=np.linalg.solve(norm_cov+self.ridge*np.eye(len(scale)),cross/scale[:,None])/scale[:,None]
            self.coef[name]=np.vstack((mean_y-mean@beta,beta)).astype('f')
        return self

    def predict(self, warped_ref, entry_delta, T_cur_from_ref, depth_scale, mode='generic', alternate_T=None, alternate_depth_scale=None):
        """flip/shuffle change ONLY response conditioning; keep actual geometric warp fixed."""
        w,d,ctx=self._project(warped_ref,entry_delta)
        if mode in ('motion','flip','shuffle'):
            if mode=='shuffle' and alternate_T is None:
                raise ValueError("shuffle requires alternate_T from a different inference pair")
            T=alternate_T if mode=='shuffle' else T_cur_from_ref
            scale=alternate_depth_scale if mode=='shuffle' and alternate_depth_scale is not None else depth_scale
            ctx=normalized_twist(T,scale)*(-1 if mode=='flip' else 1)
            head='motion'
        elif mode=='base': ctx=None; head=mode
        elif mode=='generic': head=mode
        else: raise ValueError(mode)
        return (self._design(w,d,ctx)@self.coef[head]).reshape(np.shape(warped_ref))
