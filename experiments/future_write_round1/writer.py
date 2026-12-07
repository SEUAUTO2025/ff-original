"""Predict the missing patch-value update in the native cache from cheap observations."""
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import triton
import triton.language as tl
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/motion_writer_round1'))
from write import Writer
OUT=ROOT/'outputs/write_value_round1/future'

@triton.jit
def _add_values(pointers, delta, page, gain, L:tl.constexpr, B:tl.constexpr):
    patch=tl.program_id(0);layer=tl.program_id(1);q=tl.arange(0,B)
    pool=tl.load(pointers+layer).to(tl.pointer_type(tl.bfloat16))
    base=pool+((page*2+1)*576+patch)*B+q
    val=tl.load(base).to(tl.float32)+gain*tl.load(delta+(patch*L+layer)*B+q).to(tl.float32)
    tl.store(base,val)

class Predictor(Writer):
    def __init__(self,s,variant='features',gain=1.):
        super().__init__(s,'project');self.frame=None;self.gain=gain;self.variant=variant
        self.coeff=None
        if variant!='features':
            f=torch.load(OUT/'weights.pt',map_location=s.model.device,weights_only=True)
            self.coeff=f[variant].bfloat16().contiguous()
        self.dino_rope=None
    @torch.inference_mode()
    def encode(self):
        torch.compiler.cudagraph_mark_step_begin()
        agg=self.s.model._native.aggregator
        dino=agg.patch_embed
        rgb=self.frame.reshape(1,3,288,512)
        local=F.avg_pool2d(rgb,8,8).reshape(3,18,2,32,2).permute(1,3,0,2,4).reshape(576,12)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            x,hw=dino.prepare_tokens_with_masks((rgb-agg._resnet_mean.reshape(1,3,1,1))/agg._resnet_std.reshape(1,3,1,1))
            if self.dino_rope is None:self.dino_rope=dino.rope_embed(H=hw[0],W=hw[1])
            for block in dino.blocks[:2]:
                x=block([x],[self.dino_rope])[0]
            z=x[:,dino.n_storage_tokens+1:].float().reshape(576,1024)
            z=F.layer_norm(z,(1024,))[:,::32].clamp(-4,4)
        return torch.cat([local,z],dim=-1)
    def remember(self,p):
        super().remember(p)
        self.oldfeat=self.encode()
    def design(self,p):
        cur=self.encode();idx=self.correspond(p);old=self.oldfeat[idx];diff=cur-old
        ones=torch.ones_like(diff[:,:1])
        rows=torch.stack([(self.grid%32).float()/16-1.,(self.grid//32).float()/9-1],1)
        move=torch.stack([((self.grid%32)-(idx%32)).float()/8,((self.grid//32)-(idx//32)).float()/8],1)
        depth=p['depth'][-1].reshape(288,512)[8::16,8::16].reshape(-1)
        rel=(depth/depth.median().clamp_min(1e-6)).clamp(.125,8).log()[:,None]
        seen=(p['depth_conf'][-1].reshape(288,512)[8::16,8::16].reshape(-1,1)>0).float()
        # Include local image innovation, its magnitude, spatial/geometry coordinates and a small donor descriptor.
        X=torch.cat([ones,diff,diff.abs(),cur[:,::4],old[:,::4],rows,move,rel,seen,diff[:,:12].mean(1,keepdim=True)*rows],1)
        return X.clamp(-6,6).contiguous(),idx
    def publish(self,p):
        X,idx=self.design(p)
        super().publish(p,patch_indices=idx)
        delta=(X.bfloat16()@self.coeff).contiguous()
        pool=self.s._paged;page=dict(pool.active)[pool.count-1]
        _add_values[(576,24)](self.pointers,delta,page,self.gain,24,1024)
