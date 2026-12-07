"""Use full angular resolution only while forming the eight permanent scene anchors.

The response variant fits a scene-specific update to the *values* of the eight
coarse pages with paired queries from the two prefix passes. All subsequent
arrivals use a single ordinary coarse neural stream.
"""
import copy
import time
from types import MethodType

import torch
from torch.nn import functional as F

import fast_region
from grid import Stream
from lingbot_map2.layers.flashinfer_cache import PagedKVCache


def query_ids(hw, frames, device):
    h, w = hw
    # Same angular sites at each resolution plus all five special queries.
    ys = ((torch.arange(3, device=device) + .5) * h / 3).long()
    xs = ((torch.arange(4, device=device) + .5) * w / 4).long()
    patch = (ys[:, None] * w + xs).flatten()
    offsets = h * w * torch.arange(frames, device=device)
    return torch.cat(((offsets[:, None] + patch).flatten(),
                      torch.arange(frames * h * w, frames * (h * w + 5), device=device)))


def hook_prefix(stream, hw, student):
    records = []
    def observe(q, k, v):
        out = F.scaled_dot_product_attention(q, k, v)
        count = q.shape[-2] // (hw[0] * hw[1] + 5)
        ids = query_ids(hw, count, q.device)
        responses = out[0, :, ids, :].float()
        design = None
        if student:
            patches = count * hw[0] * hw[1]
            with torch.autocast(q.device.type,enabled=False):
                scores = q[0, :, ids, :].float() @ k[0].float().transpose(-2, -1)
                weights = (scores * (q.shape[-1] ** -.5)).softmax(-1)[..., :patches]
                design = weights @ v[0, :, :patches, :].float()
        records.append((responses, design))
        return out
    stream.prefix_attention = observe
    return records


def response_map(design, residual):
    # Per-head ridge on the patch-value contribution; special values are fixed.
    design=design.float()
    residual=residual.float()
    g = design.transpose(-2, -1) @ design
    ridge = .1 * g.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-8)
    eye = torch.eye(g.shape[-1], device=g.device)
    return torch.linalg.solve(g + ridge[:, None, None] * eye, design.transpose(-2, -1) @ residual)


def inject(low, high, mode, records):
    lp = [j for i,j in low.active]
    hp = [j for i,j in high.active]
    assert [i for i,_ in low.active] == [i for i,_ in high.active] == list(range(8))
    li = torch.tensor(lp,device=low.device)
    hi = torch.tensor(hp,device=low.device)
    for layer,(dst,src) in enumerate(zip(low.pool,high.pool)):
        old = dst[:,1].index_select(0,li).float()
        if mode in ('response','shuffle'):
            yr,x = records[0][layer]
            yt,_ = records[1][layer]
            if mode=='shuffle':
                # Preserve each token role's per-head distribution and exact cost.
                # Break time and spatial correspondences inside the prefix.
                patch=yt[:,:96].reshape(yt.shape[0],8,12,yt.shape[-1]).roll((4,6),(1,2))
                special=yt[:,96:].reshape(yt.shape[0],8,5,yt.shape[-1]).roll(4,1)
                yt=torch.cat((patch.flatten(1,2),special.flatten(1,2)),dim=1)
            weight = response_map(x, yt - yr)
            change = torch.einsum('fphc,hcd->fphd',old,weight)
            # Bound extrapolation on individual rays outside the sampled query subspace.
            norm = torch.linalg.vector_norm
            cap = (.5 * norm(old,dim=-1,keepdim=True) / norm(change,dim=-1,keepdim=True).clamp_min(1e-8)).clamp(max=1)
            updated = old + .5 * cap * change
        else:
            v = src[:,1].index_select(0,hi).flatten(-2).transpose(1,2)
            hw = F.interpolate(v.float().reshape(8,-1,18,32), size=(14,24),
                               mode='bilinear',align_corners=False,antialias=True)
            pooled = hw.flatten(2).transpose(1,2).reshape_as(old)
            updated = old.lerp(pooled,.5)
        dst[:,1].index_copy_(0,li,updated.to(dst.dtype))


def install(model,name):
    mode,width = name.split('_')
    if mode not in ('plain','pooled','response','shuffle') or width!='384':
        raise ValueError(name)
    fast_region.install(model,'uniform_384')
    create_low = model.create_stream

    def create(owner,**kwargs):
        low = create_low(**kwargs)
        teacher = None
        hi = None
        records = None
        if mode!='plain':
            teacher = copy.copy(owner)
            teacher.cache_factory = lambda **kw: fast_region.activate(PagedKVCache(**dict(kw,window=1,capacity=8)))
            hi = Stream(teacher,**kwargs)
            teacher._stream = hi
            if mode in ('response','shuffle'):
                records = (hook_prefix(low,(14,24),True),hook_prefix(hi,(18,32),False))
        online,close = low.online,low.close
        low.tracking_stats = {'prefix_frames':8,'prefix_gpu_sync_seconds':0.}
        def release():
            nonlocal hi,teacher,records
            if hi is not None:
                pool=hi._paged
                hi.close()
                if pool is not None:
                    # The fused write functions close over their cache. Break their
                    # cycle immediately so the temporary native allocations expire.
                    for name in ('begin','write','write_packed'):
                        if name in vars(pool):
                            delattr(pool,name)
            if records is not None:
                for items in records:
                    items.clear()
                del low.prefix_attention
            hi=teacher=records=None
        def step(frame,*,persistent=True):
            if low.ready:
                return online(frame,persistent=persistent)
            torch.cuda.synchronize()
            start = time.perf_counter()
            full = None
            if hi is not None:
                full = hi.online(frame,persistent=persistent)
            result = online(frame,persistent=persistent)
            if low.ready and hi is not None:
                # Prefix-only signals for independent no-label scene calibration audits.
                low.anchor_predictions = {}
                for label,pred in [('native',full),('coarse',result)]:
                    low.anchor_predictions[label+'_pose'] = pred['poses_c2w'].reshape(-1,4,4).detach().clone()
                    low.anchor_predictions[label+'_k'] = pred['intrinsics'].reshape(-1,3,3).detach().clone()
                    low.anchor_predictions[label+'_depth'] = pred['depth'].reshape(-1,288,512)[:,4::8,4::8].detach().contiguous()
                inject(low._paged,hi._paged,mode,records)
                release()
            torch.cuda.synchronize()
            low.tracking_stats['prefix_gpu_sync_seconds'] += time.perf_counter()-start
            if low.ready:
                low.tracking_stats['prefix_peak_allocated_gib'] = torch.cuda.max_memory_allocated()/2**30
                low.online=online
            return result
        def end():
            release()
            close()
        low.online=step
        low.close=end
        return low
    model.create_stream=MethodType(create,model)
    return model
