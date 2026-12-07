"""Recover the dense DINO feature grid from sparse current-frame work and a paired exact keyframe."""
from types import MethodType

import torch
from torch.nn import functional as F

import fast_region
import grid


class SamplingGrid:
    def __init__(self, height, width, stride, device):
        y, x = torch.meshgrid(torch.arange(height, device=device),
                              torch.arange(width, device=device), indexing='ij')
        coords = torch.stack([y.flatten(), x.flatten()], dim=1)
        if stride == 4:
            keep = (coords[:, 0] % 2 == 0) & (coords[:, 1] % 2 == 0)
        elif stride == 2:
            keep = coords.sum(dim=1) % 2 == 0
        else:
            raise ValueError('Expected a 1/4 or 1/2 DINO feature budget')
        self.ids = torch.where(keep)[0]
        # Positions refer to the original patch grid even inside the narrow suffix.
        distance = (coords[:, None] - coords[None, :]).float().square().sum(dim=-1)
        self.temporal_penalty = distance.mul(.002).masked_fill(distance > 20., 100.)
        spatial = distance.index_select(1, self.ids)
        self.spatial_penalty = spatial.mul(.025).masked_fill(spatial > 16., 100.)
        self.hw = (height, width)


def describe(shallow):
    # Use the same fixed set of channels in each frame. The full token enters DINO.
    return F.normalize(shallow[..., ::8].float().contiguous(), dim=-1)


def neighbours(query, source, penalty):
    cost = (1 - query @ source.T).clamp_min(0) + penalty
    best, ids = cost.topk(4, dim=-1, largest=False)
    weight = (best.float() + .002).reciprocal().square()
    return ids, weight / weight.sum(dim=-1, keepdim=True), best[:, 0]


def interpolate_tokens(values, indices, weight):
    return (values[indices].float() * weight[..., None]).sum(dim=1)


def spatial_read(shallow, sparse, lattice):
    keys = shallow.index_select(0, lattice.ids)
    ids, weight, _ = neighbours(shallow, keys, lattice.spatial_penalty)
    dense = interpolate_tokens(sparse, ids, weight)
    return dense.index_copy(0, lattice.ids, sparse.float())


def transfer(shallow, anchor, detail, lattice, mode):
    ids, weight, distance = neighbours(shallow, anchor, lattice.temporal_penalty)
    gate = ((.50 - distance) / .35).clamp(0, 1)
    if mode == 'shift':
        # Deliberately misalign the observed detail while preserving computation and value distribution.
        detail = detail.roll(lattice.hw[1] * (lattice.hw[0] // 2), dims=0)
    return interpolate_tokens(detail, ids, weight) * gate[:, None]


def kernel_bank(shallow,detail,lattice):
    device=shallow.device.type
    with torch.autocast(device_type=device,enabled=False):
        # A feature kernel and a spatial kernel are both positive semidefinite.
        # Do not truncate the spatial kernel here; a hard neighbourhood mask can
        # break the positive-definiteness required by the linear solve.
        y,x=torch.meshgrid(torch.arange(lattice.hw[0],device=shallow.device),
                           torch.arange(lattice.hw[1],device=shallow.device),indexing='ij')
        coords=torch.stack((y.flatten(),x.flatten()),dim=1).float()
        distance=(coords[:,None]-coords[None,:]).square().sum(-1)
        spatial=distance.mul(-.035).exp()
        kernel=(5*((shallow @ shallow.T).clamp(-1,1)-1)).exp()*spatial
        kernel.diagonal().add_(.025)
        center=detail.mean(0,keepdim=True)
        coefficients=torch.linalg.solve_ex(kernel,detail-center).result
    return spatial,center,coefficients


def evaluate_kernel(current,reference,bank):
    spatial,center,coefficients=bank
    with torch.autocast(device_type=current.device.type,enabled=False):
        kernel=(5*((current@reference.T).clamp(-1,1)-1)).exp()*spatial
        return kernel@coefficients+center


class EncoderTransport:
    def __init__(self, encoder, mode, stride, prefix):
        self.encoder = encoder
        self.mode = mode
        self.stride = stride
        self.prefix = prefix
        self.lattice = None
        self.anchor = None
        self.detail = None
        self.landmark_bias = None
        self.kernel = None
        self.persistent = False

    def blocks(self, tokens, phase, start, end):
        for index in range(start, end):
            tokens = self.encoder.blocks[index]([tokens], [phase])[0]
        return tokens

    def sparse_tokens(self, tokens, phase, end):
        extras = self.encoder.n_storage_tokens + 1
        keep = self.lattice.ids
        packed = torch.cat((tokens[:, :extras], tokens[:, extras:].index_select(1, keep)), dim=1)
        sampled_phase = tuple(p.index_select(-2, keep) for p in phase)
        return self.blocks(packed, sampled_phase, self.prefix, end)

    def sparse(self,tokens,phase):
        extras = self.encoder.n_storage_tokens + 1
        out = self.sparse_tokens(tokens,phase,len(self.encoder.blocks))
        return self.encoder.norm(out)[:, extras:][0]

    def bridge(self,split,phase,keys):
        enc=self.encoder
        end=len(enc.blocks)-4
        extras=enc.n_storage_tokens+1
        current=split[-1,extras:]
        landmarks=self.lattice.ids
        if self.persistent:
            dense=self.blocks(split,phase,self.prefix,end)
            if self.mode in ('bridge','bridgekernel'):
                probe=self.sparse_tokens(split[-1:],phase,end)
                sampled_delta=probe[0,extras:]-current.index_select(0,landmarks)
                approx=spatial_read(keys,sampled_delta,self.lattice)
                self.anchor=keys.clone()
                self.detail=dense[-1,extras:].float()-current.float()-approx
                self.landmark_bias=(dense[-1:,:extras]-probe[:,:extras]).clone()
                if self.mode=='bridgekernel':
                    self.kernel=kernel_bank(keys,self.detail,self.lattice)
        else:
            sparse=self.sparse_tokens(split,phase,end)
            delta=sparse[0,extras:]-current.index_select(0,landmarks)
            update=spatial_read(keys,delta,self.lattice)
            if self.mode=='bridge':
                update=update+transfer(keys,self.anchor,self.detail,self.lattice,'paired')
            elif self.mode=='bridgekernel':
                update=update+evaluate_kernel(keys,self.anchor,self.kernel)
            # Only estimate the residual accumulated by skipped token rows. Every
            # original shallow patch goes into the final four full-context DINO layers.
            patches=(current.float()+update).to(split.dtype)[None]
            specials=sparse[:,:extras]
            if self.mode in ('bridge','bridgekernel'):
                specials=specials+self.landmark_bias
            dense=torch.cat((specials,patches),dim=1)
        out=self.blocks(dense,phase,end,len(enc.blocks))
        return enc.norm(out)[:,extras:]

    def atlas(self,split,phase,keys):
        """Distill the middle encoder stage on one current key, using its own intermediate outputs."""
        enc=self.encoder
        extras=enc.n_storage_tokens+1
        end=len(enc.blocks)-4
        if self.persistent:
            dense=self.blocks(split,phase,self.prefix,end)
            residual=dense[-1,extras:].float()-split[-1,extras:].float()
            self.anchor=keys.clone()
            if self.mode in ('atlasnearest','atlasmean'):
                self.detail=residual.clone()
            else:
                self.kernel=kernel_bank(keys,residual,self.lattice)
            self.landmark_bias=(dense[-1:,:extras]-split[-1:,:extras]).clone()
        else:
            if self.mode=='atlasnearest':
                ids,weight,_=neighbours(keys,self.anchor,self.lattice.temporal_penalty)
                learned=interpolate_tokens(self.detail,ids,weight)
            elif self.mode=='atlasmean':
                learned=self.detail.mean(0,keepdim=True)
            else:
                learned=evaluate_kernel(keys,self.anchor,self.kernel)
            if self.mode=='atlasshift':
                learned=learned.roll(self.lattice.hw[1]*(self.lattice.hw[0]//2),dims=0)
            patches=split[:,extras:]+learned[None].to(split.dtype)
            dense=torch.cat((split[:,:extras]+self.landmark_bias,patches),dim=1)
        out=self.blocks(dense,phase,end,len(enc.blocks))
        return enc.norm(out)[:,extras:]

    def forward(self, pixels):
        enc = self.encoder
        tokens, (height, width) = enc.prepare_tokens_with_masks(pixels)
        if self.lattice is None:
            self.lattice = SamplingGrid(height, width, self.stride, pixels.device)
        if self.lattice.hw != (height, width):
            raise ValueError('DINO source resolution changed inside a stream')
        phase = enc.rope_embed(H=height, W=width)
        split = self.blocks(tokens, phase, 0, self.prefix)
        extras = enc.n_storage_tokens + 1
        keys = describe(split[-1, extras:])
        if self.mode.startswith('atlas'):
            return self.atlas(split,phase,keys)
        if self.mode in ('bridge','bridgeplain','bridgekernel'):
            return self.bridge(split,phase,keys)
        if self.persistent:
            exact = self.blocks(split, phase, self.prefix, len(enc.blocks))
            patches = enc.norm(exact)[:, extras:]
            if self.mode in ('paired', 'shift', 'innovation','kernel'):
                # Measure the error caused by this exact coreset on the same image and weights.
                approx = spatial_read(keys, self.sparse(split[-1:], phase), self.lattice)
                self.anchor = keys.clone()
                if self.mode == 'innovation':
                    self.detail = patches[-1].float().clone()
                    self.landmark_bias = (self.detail - approx).index_select(0,self.lattice.ids)
                else:
                    self.detail = patches[-1].float() - approx
                    if self.mode=='kernel':
                        self.landmark_bias=kernel_bank(keys,self.detail,self.lattice)
            return patches
        if len(tokens) != 1:
            raise ValueError('A read-only arrival must contain one image')
        sparse = self.sparse(split, phase)
        approx = spatial_read(keys, sparse, self.lattice)
        if self.mode == 'innovation':
            indices, weight, distance = neighbours(keys, self.anchor, self.lattice.temporal_penalty)
            prior = interpolate_tokens(self.detail, indices, weight)
            gate = ((.50-distance)/.35).clamp(0,1)[:,None]
            # First align the entire native map. The new neural measurements then update
            # this prediction at the sparse landmarks. Diffuse only the measured change.
            prior = gate*prior + (1-gate)*approx
            landmarks = self.lattice.ids
            sampled_keys = keys.index_select(0,landmarks)
            reference_keys = self.anchor.index_select(0,landmarks)
            penalty = self.lattice.temporal_penalty.index_select(0,landmarks).index_select(1,landmarks)
            idx, w, dist = neighbours(sampled_keys,reference_keys,penalty)
            bias = interpolate_tokens(self.landmark_bias,idx,w)*((.50-dist)/.35).clamp(0,1)[:,None]
            innovation = sparse.float()+bias-prior.index_select(0,landmarks)
            approx = prior + spatial_read(keys, innovation, self.lattice)
        elif self.mode=='kernel':
            approx=approx+evaluate_kernel(keys,self.anchor,self.landmark_bias)
        elif self.mode in ('paired', 'shift'):
            if self.anchor is None:
                raise RuntimeError('Read-only frame requires a paired DINO keyframe')
            approx = approx + transfer(keys, self.anchor, self.detail, self.lattice, self.mode)
        return approx[None].to(sparse.dtype)


def attach(model, *, mode, stride, prefix=4):
    base_create = model.create_stream
    encoder = model._native.aggregator.patch_embed

    def create(owner, **kwargs):
        stream = base_create(**kwargs)
        online = stream._online
        transport = EncoderTransport(encoder, mode, stride, prefix)

        def process(frame, *, persistent):
            transport.persistent = persistent
            original = encoder.forward
            encoder.forward = transport.forward
            old_anchor, old_detail, old_bias, old_kernel = transport.anchor, transport.detail, transport.landmark_bias, transport.kernel
            try:
                return online(frame, persistent=persistent)
            except BaseException:
                transport.anchor, transport.detail = old_anchor, old_detail
                transport.landmark_bias, transport.kernel = old_bias, old_kernel
                raise
            finally:
                encoder.forward = original

        stream._online = process
        return stream

    model.create_stream = MethodType(create, model)
    return model


def install(model, name):
    family, width = name.split('_')
    width = int(width)
    stride = int(family[-1])
    mode = family[:-1]
    if mode not in ('paired', 'shift', 'spatial', 'innovation','bridge','bridgeplain','kernel','bridgekernel','atlas','atlasshift','atlasnearest','atlasmean') or stride not in (2, 4):
        raise ValueError(name)
    if width in (416,448):
        grid.SIZES[width] = {416:(240,416),448:(256,448)}[width]
    fast_region.install(model, 'native' if width == 512 else 'uniform_'+str(width))
    return attach(model, mode=mode, stride=stride,prefix=stride if mode.startswith('atlas') else 4)
