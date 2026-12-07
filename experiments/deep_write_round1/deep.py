"""Compute the last eight genuine layer pairs specifically to write deep spatial evidence."""
from pathlib import Path
import sys
import numpy as np
import torch
import triton
import triton.language as tl
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/write_value_round1/deep_write'
sys.path.insert(0,str(ROOT/'experiments/prefix_writer_round1'))
from prefix import Prefix,masked,_remaining,FULL
from write import Writer
from lingbot_map2.aggregator.base import unpack_tokens,finish_global
from lingbot_map2.aggregator.stream import prepare_global,Stream

FIRST=16;DEEP=FULL^((1<<FIRST)-1)
@triton.jit
def _copy_tail(ptr,ix,phase,source,target,FIRST_LAYER:tl.constexpr):
    p=tl.program_id(0);layer=tl.program_id(1)+FIRST_LAYER;bank=tl.program_id(2)
    arr=tl.load(ptr+layer).to(tl.pointer_type(tl.bfloat16));src=tl.load(ix+p);v=tl.arange(0,1024)
    a=((source*2+bank)*576+src)*1024;b=((target*2+bank)*576+p)*1024;z=tl.load(arr+a+v).to(tl.float32)
    if bank==0:
        j=2*(p*32+(v%64)//2);z=z*tl.load(phase+j)+tl.where(v%2==0,-1.,1.)*tl.load(phase+j+1)*tl.load(arr+a+(v^1)).to(tl.float32)
    tl.store(arr+b+v,z)

class Deep(Writer):
    def __init__(self,s,policy='collect'):
        super().__init__(s,'project');self.policy=policy;self._img=None;self.armed=-1;self.quiet=False;self.capture={};self.donor=None;self.events=[]
        self.hooks=[];agg=s.model._native.aggregator
        # Point on the real stream, not a replay: last prefix frame of an 8-frame call, otherwise current single frame.
        if policy not in ('oracle','warp'):
            for layer in (0,FIRST):
                def hook(mod,args,level=layer):
                    if self.s.rid==self.armed and not self.quiet:self.capture[level]=(self.s.rid,args[0][-1].detach().clone())
                self.hooks.append(agg.frame_blocks[layer].register_forward_pre_hook(hook))
        self.weight=None;self.gain=1.;self.spatial=None
        if policy in ('diag','ridge','shuffle','identity','weak','ridge_special'):
            weight=np.load(OUT/'weights.npz');name='diag' if policy=='diag' else 'ridge';self.weight=torch.from_numpy(weight[name]).to(s.model.device,dtype=torch.bfloat16);self.gain=.5 if policy=='weak' else 1.
        self.source_capture=policy not in ('oracle','warp')
    @property
    def frame(self):return self._img
    @frame.setter
    def frame(self,image):self._img=image;self.armed=self.s.rid
    def close(self):
        for h in self.hooks:h.remove()
    def state(self):
        assert all(self.capture[i][0]==self.s.rid for i in (0,FIRST)),(self.s.rid,{k:v[0] for k,v in self.capture.items()})
        return self.capture[0][1],self.capture[FIRST][1]
    def remember(self,p):
        super().remember(p);masked(self.s._paged)
        if self.source_capture:self.donor=self.state()
    def positions(self):
        agg=self.s.model._native.aggregator;dev=self.s.model.device;t=self.s._count
        if self.spatial is None:
            spatial=agg.position_getter(1,18,32,device=dev)+1;self.spatial=torch.cat((spatial.new_zeros((1,5,2)),spatial),1)
        return self.spatial,agg.rope3d(1,18,32,5,device=dev,f_start=t,f_end=t+1)
    def entrance(self,ids):
        ag=self.s.model._native.aggregator;t=self.s._count;eold,hold=self.donor
        ih=torch.cat((ids.new_tensor([0,1,2,3,4]),ids+5));ht=hold[ih].clone()
        if self.policy=='carry':
            sp,tp=self.positions();return ht[None,None],sp,tp
        now,sp,tp=ag.embed(self.frame,t);x=now.reshape(581,1024)[5:].float()-eold[ih[5:]].float()
        if self.policy=='carry_paid':
            return ht[None,None],sp,tp
        if self.policy=='shuffle':x=x[(torch.arange(576,device=x.device)*137+73)%576]
        if self.policy=='unit':delta=x
        elif self.policy=='diag':delta=x*self.weight.float()
        else:delta=(x.to(torch.bfloat16)@self.weight).float()*self.gain
        ht[5:]=(ht[5:].float()+delta).to(ht.dtype)
        if self.policy=='ridge_special':ht[:5]=(ht[:5].float()+delta.mean(0,keepdim=True)).to(ht.dtype)
        return ht[None,None],sp,tp
    def publish(self,p):
        s=self.s;pool=s._paged;t=pool.count;assert t==s._count;src=self.cur['t'];self.quiet=True
        oldbanks=s._camera;srcpage=self.cur['page']
        try:
            if self.policy=='oracle':
                Stream.online(s,self.frame,persistent=True);page=dict(pool.active)[t]
            else:
                pool.begin();page=pool.pending['page'];ids=self.grid if self.policy=='identity' else self.correspond(p)
                if self.policy=='warp':
                    ratio=(self.phase(t)[5:]*self.phase(src)[5:][ids].conj()).contiguous();_copy_tail[(576,8,2)](self.pointers,ids,torch.view_as_real(ratio),srcpage,page,FIRST)
                else:
                    torch.compiler.cudagraph_mark_step_begin();model=s.model;agg=model._native.aggregator;compiled=model._compiled
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        token,sp,tp=self.entrance(ids)
                        for level in range(FIRST,24):
                            b=agg.global_blocks[level];frame=agg.frame_blocks[level](token.reshape(1,581,1024),pos=sp).reshape(1,1,581,1024)
                            packed,q,k,v=compiled[level][0](frame,tp) if compiled is not None else prepare_global(b,frame,tp)
                            nat=lambda u:unpack_tokens(u,1,581,5)[0,:,0].transpose(0,1).to(pool.dtype)
                            pool.write(level,nat(k),nat(v))
                            if level<23:
                                out=pool.run(level,q[0].transpose(0,1).to(pool.dtype));token=unpack_tokens(compiled[level][1](packed,out) if compiled is not None else finish_global(b,packed,out),1,581,5)
                    assert pool.pending['written']==set(range(FIRST,24))
                pool.pending['written']=set(range(24));pool.commit();s._count+=1
            pool.visibility[t]=DEEP
            ratio=(self.phase(t)[:5]*self.phase(src)[:5].conj()).contiguous();_remaining[(24,2,5)](self.pointers,torch.view_as_real(ratio),0,src,t,pool.patch_pages)
            s._camera=[{k:torch.cat((v,v[:,:,-1:]),2) for k,v in b.items()} for b in oldbanks]
            self.events.append([s.rid,t])
        finally:self.quiet=False
