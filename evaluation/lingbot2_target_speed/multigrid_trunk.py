"""Run interior geometry blocks on selected rays and lift their residual to full-resolution tokens."""
from types import MethodType

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from early_tile_queries import add_short_plan
from fast_region import activate
from grid import GridStream, Stream, restore_grid
from lingbot_map2.aggregator.base import finish_global, unpack_tokens
from lingbot_map2.aggregator.stream import prepare_global
from lingbot_map2.layers.flashinfer_cache import PagedKVCache
from lingbot_map2.utils.pose_enc import decode_predictions


@triton.jit(do_not_specialize=['page', 'tail'])
def _repeat_write(K, V, pool, page, tail,
                  KS0: tl.constexpr, KS1: tl.constexpr, KS2: tl.constexpr,
                  VS0: tl.constexpr, VS1: tl.constexpr, VS2: tl.constexpr,
                  H: tl.constexpr, W: tl.constexpr, SY: tl.constexpr, SX: tl.constexpr,
                  SPECIAL_PAGE: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr,
                  BLOCK: tl.constexpr):
    token = tl.program_id(0)
    part = tl.program_id(1)*BLOCK + tl.arange(0,BLOCK)
    head, dim = part//DIM, part%DIM
    y, x = token//W, token%W
    count = H*W
    small = (H//SY)*(W//SX)
    src = tl.where(token<count, (y//SY)*(W//SX)+x//SX, small+token-count)
    key = tl.load(K+src*KS0+head*KS1+dim*KS2, part<HEADS*DIM)
    value = tl.load(V+src*VS0+head*VS1+dim*VS2, part<HEADS*DIM)
    tail_index = tail+token-count
    dest = tl.where(token<count,page,SPECIAL_PAGE+tail_index//count)
    idx = tl.where(token<count,token,tail_index%count)
    ptr = pool+((dest*2*count+idx)*HEADS*DIM+part)
    tl.store(ptr,key,part<HEADS*DIM)
    tl.store(ptr+count*HEADS*DIM,value,part<HEADS*DIM)


class RayGrid:
    """Physical ray coordinates of the retained nodes; each node retains its own native RoPE."""
    def __init__(self,h,w,sy,sx,device):
        if h%sy or w%sx:
            raise ValueError('Ray grid must divide the patch lattice')
        self.h,self.w,self.sy,self.sx = h,w,sy,sx
        small_h, small_w = h//sy,w//sx
        rep = torch.arange(h*w,device=device).view(h,w)[sy-1::sy,sx-1::sx].reshape(-1)
        self.index = torch.cat((torch.arange(5,device=device),5+rep))
        y,x = torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
        fy = ((y.flatten().float()-(sy-1))/sy).clamp(0,small_h-1)
        fx = ((x.flatten().float()-(sx-1))/sx).clamp(0,small_w-1)
        iy,ix = fy.long(),fx.long()
        by,bx = fy-iy, fx-ix
        neighbour=[]
        weights=[]
        for dy,wy in ((0,1-by),(1,by)):
            for dx,wx in ((0,1-bx),(1,bx)):
                neighbour.append((iy+dy).clamp(max=small_h-1)*small_w+(ix+dx).clamp(max=small_w-1))
                weights.append(wy*wx)
        self.neighbour=torch.stack(neighbour,dim=1)
        self.weights=torch.stack(weights,dim=1)
        self.eye=torch.eye(4,device=device)
        self.coarse_eye=torch.eye(len(rep),device=device)

    def affine(self, fine, coarse):
        """Fit four affine coordinates in the current entry features, with a bilinear prior."""
        with torch.autocast(fine.device.type,enabled=False):
            values=coarse[0,0,5:,::8].float()[self.neighbour]
            prior=(values*self.weights[:,:,None]).sum(1,keepdim=True)
            centered=values-values.mean(1,keepdim=True)
            target=fine[0,0,5:,::8].float()-prior[:,0]
            gram=centered@centered.transpose(1,2)
            ridge=.2*gram.diagonal(dim1=1,dim2=2).mean(1,keepdim=True).clamp_min(1.e-5)
            system=gram+ridge[:,:,None]*self.eye
            correction,_=torch.linalg.solve_ex(system,centered@target[:,:,None])
            weights=self.weights+correction[:,:,0]
            weights=weights-weights.mean(1,keepdim=True)+.25
            nodes=self.index[5:]-5
            weights[nodes]=self.weights[nodes]
            return weights

    def kernel_coordinates(self,fine,coarse):
        """Use same-frame coarse rays to extend the locally unexplained feature component."""
        with torch.autocast(fine.device.type,enabled=False):
            px=fine[0,0,5:].float()
            cx=coarse[0,0,5:].float()
            local=px.new_zeros(len(px),len(cx)).scatter_add_(1,self.neighbour,self.affine(fine,coarse))
            centered=cx-cx.mean(0)
            missing=px-local@cx
            gram=(centered@centered.T)/centered.shape[1]
            rhs=(centered@missing.T)/centered.shape[1]
            ridge=.15*gram.diagonal().mean().clamp_min(1.e-6)
            coeff,_=torch.linalg.solve_ex(gram+ridge*self.coarse_eye,rhs)
            correction=coeff.T
            coeffs=local+correction-correction.mean(1,keepdim=True)
            kept=self.index[5:]-5
            coeffs[kept]=local[kept]
            return coeffs

    def coefficients(self, fine, coarse, guided):
        if guided=='affine':
            return self.affine(fine,coarse)
        if guided=='kernel':
            return self.kernel_coordinates(fine,coarse)
        if not guided:
            return self.weights
        query=F.normalize(fine[...,5:,::8].reshape(self.h*self.w,-1).float(),dim=-1)
        key=F.normalize(coarse[...,5:,::8].reshape(len(self.index)-5,-1).float(),dim=-1)
        cosine=(query[:,None,:]*key[self.neighbour]).sum(-1)
        weight=self.weights*torch.exp(12*(cosine-1))
        return weight/weight.sum(1,keepdim=True).clamp_min(1.e-15)

    def lift(self, fine, coarse, updated, weights, detail):
        values=updated[0,0,5:]
        if detail:
            values=values-coarse[0,0,5:]
        dense=weights.shape[1]!=self.weights.shape[1]
        if not dense:
            update=torch.sum(values[self.neighbour]*weights[...,None].to(values.dtype),dim=1)
        else:
            update=weights.to(torch.bfloat16)@values.to(torch.bfloat16)
        patch=fine[0,0,5:]+update if detail else update
        if dense:
            patch[self.index[5:]-5]=updated[0,0,5:].to(patch.dtype)
        return torch.cat((updated[0,0,:5],patch),dim=0)[None,None]


def cache_for_grid(**kwargs):
    return activate(PagedKVCache(**kwargs))


class MultigridStream(GridStream):
    def __init__(self,model,*,low_hw,interval,sy,sx,guided,detail,**kwargs):
        super().__init__(model,low_hw=low_hw,mixed=False,**kwargs)
        self.interval=interval
        self.guided,self.detail=guided,detail
        self.lattice=RayGrid(low_hw[0]//16,low_hw[1]//16,sy,sx,model.device)

    def _online(self,frame,*,persistent):
        if self._paged is not None:
            self._paged.read_low=not persistent
        if persistent:
            if self.low_hw==self.high_hw:
                return Stream._online(self,frame,persistent=True)
            return super()._online(frame,persistent=True)
        rgb=self.owner.prepare(frame).detach().to(self.owner.device,copy=True)
        if tuple(rgb.shape[-2:])!=self.high_hw or rgb.shape[:2]!=(1,1):
            raise ValueError('Expected one camera view in the native image grid')
        if self.low_hw!=self.high_hw:
            rgb=F.interpolate(rgb[0],self.low_hw,mode='bilinear',align_corners=False,antialias=True)[None]
        pred=self._read(rgb)
        return restore_grid(pred,self.low_hw,self.high_hw) if self.low_hw!=self.high_hw else pred

    def enter_segment(self,tokens):
        fine=tokens.clone()
        coarse=tokens.index_select(2,self.lattice.index)
        return fine,coarse,self.lattice.coefficients(fine,coarse,self.guided)

    def lift_at(self,layer,local,fine,coarse,updated,weights):
        return self.lattice.lift(fine,coarse,updated,weights,self.detail)

    def _read(self,rgb):
        native=self.owner._native
        agg=native.aggregator
        lattice=self.lattice
        pool=self._paged
        add_short_plan(pool,len(lattice.index))
        pool.begin()
        features=[]
        first,last=self.interval
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=rgb.is_cuda):
            tokens,spatial,temporal=agg.embed(rgb,self._count)
            short_spatial=spatial.index_select(-2,lattice.index)
            short_temporal=temporal.index_select(-2,lattice.index)
            for layer,block in enumerate(agg.global_blocks):
                if layer==first:
                    fine,coarse,coeff=self.enter_segment(tokens)
                    tokens=coarse
                short=first<=layer<=last
                count=tokens.shape[-2]
                local=agg.frame_blocks[layer](tokens.reshape(1,count,-1),
                    pos=short_spatial if short else spatial).reshape(1,1,count,-1)
                rope=short_temporal if short else temporal
                compiled=self.owner._compiled
                packed,q,k,v=(prepare_global(block,local,rope) if compiled is None
                              else compiled[layer][0](local,rope))
                if short:
                    key,value=k[0].transpose(0,1),v[0].transpose(0,1)
                    _repeat_write[(pool.patches+pool.special,triton.cdiv(pool.heads*pool.dim,256))](
                        key,value,pool.pool[layer],pool.pending['page'],pool.count*pool.special,
                        *key.stride(),*value.stride(),lattice.h,lattice.w,lattice.sy,lattice.sx,
                        pool.patch_pages,pool.heads,pool.dim,256)
                    pool.pending['written'].add(layer)
                else:
                    pool.write_packed(layer,k,v)
                out=pool.run(layer,q[0].transpose(0,1).to(pool.dtype))
                packed=(finish_global(block,packed,out) if compiled is None else compiled[layer][1](packed,out))
                tokens=unpack_tokens(packed,1,count,5)
                if layer in (4,11,17,23):
                    if short:
                        f=self.lift_at(layer,True,fine,coarse,local,coeff)
                        g=self.lift_at(layer,False,fine,coarse,tokens,coeff)
                    else:
                        f,g=local,tokens
                    features.append(torch.cat((f,g),dim=-1))
                if layer==last and last<23:
                    tokens=self.lift_at(layer,False,fine,coarse,tokens,coeff)
        with torch.autocast('cuda',enabled=False):
            poses,_=native.camera_head(features[-1].float(),self._camera)
            kw={} if self._depth_chunk_size is None else {'frames_chunk_size':self._depth_chunk_size}
            z,c=native.depth_head([a.float() for a in features],images=rgb.float(),patch_start_idx=5,**kw)
            result=decode_predictions(dict(pose_enc=poses,depth=z,depth_conf=c),self.low_hw,
                                      output_device=self.output_device)
        idx=torch.tensor([self._count],device=self.output_device)
        result['frame_indices']=idx.numpy() if self.output_device.type=='cpu' else idx
        return result


def install(model,name):
    method,width=name.split('_')
    settings={'guided':((5,20),2,2,True,True),'spatial':((5,20),2,2,False,True),
              'affine':((5,20),2,2,'affine',True),'halfaffine':((5,20),1,2,'affine',True),
              'wideaffine':((2,22),2,2,'affine',True),
              'kernel':((5,20),2,2,'kernel',True),'widekernel':((2,22),2,2,'kernel',True),
              'halfkernel':((5,20),1,2,'kernel',True),
              'nohighpass':((5,20),2,2,False,False),'wideguided':((2,22),2,2,True,True),
              'halfguided':((5,20),1,2,True,True),'identity':((5,20),1,1,False,True)}
    interval,sy,sx,guided,detail=settings[method]
    hw={512:(288,512),448:(256,448),384:(224,384)}[int(width)]
    model.local_layers=[]
    model.cache_factory=cache_for_grid
    def create(owner,**kwargs):
        if owner._stream is not None:
            raise RuntimeError('Active stream')
        owner._stream=MultigridStream(owner,low_hw=hw,interval=interval,sy=sy,sx=sx,guided=guided,
                                     detail=detail,**kwargs)
        return owner._stream
    model.create_stream=MethodType(create,model)
    return model
