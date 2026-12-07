"""Exact committed anchors and a live camera/register path through gaps in dense patch computation."""
import math
from functools import partial
from types import MethodType

import torch

from differential import install as install_dense
from lingbot_map2.aggregator.base import unpack_tokens
from lingbot_map2.aggregator.stream import prepare_global


def witnesses(h,w,device):
    y=((torch.arange(4,device=device)+.5)*h/4).long()
    x=((torch.arange(4,device=device)+.5)*w/4).long()
    return torch.cat((torch.arange(5,device=device),(5+y[:,None]*w+x[None]).flatten()))


def prepare_pair(frame_block,global_block,current,reference,spatial,temporal):
    n=current.shape[-2]
    pair=torch.cat((current,reference),dim=0).reshape(2,n,-1)
    local=frame_block(pair,pos=spatial)
    packed,q,k,v=prepare_global(global_block,local.unsqueeze(1),temporal)
    return packed,q,k,v


def combine_current(q,k,v,hist,hist_lse,area_bias):
    """Merge both attention partitions, including the native mass of the represented spatial rays."""
    B,H,N,D=q.shape
    hist=hist.reshape(B,N,H,D).transpose(1,2)
    hist_lse=hist_lse.reshape(B,N,H).transpose(1,2).float()*math.log(2.)
    with torch.autocast(q.device.type,enabled=False):
        scores=(q.float()@k.float().transpose(-2,-1))/math.sqrt(D)+area_bias
        local_lse=scores.logsumexp(dim=-1)
        local=scores.softmax(dim=-1)@v.float()
        gate=torch.sigmoid(local_lse-hist_lse)[...,None]
        return (hist.float()+(local-hist.float())*gate).to(q.dtype)


def finish_pair(block,packed,q,k,v,hist,hist_lse,area_bias,reference_end):
    out=combine_current(q,k,v,hist,hist_lse,area_bias)
    agg=block.attn
    value=packed+block.ls1(agg.proj_drop(agg.proj(out.transpose(1,2).reshape_as(packed))))
    value=value+block.ls2(block.mlp(block.norm2(value)))
    value=unpack_tokens(value,1,value.shape[1],5)
    return reference_end+(value[0:1]-value[1:2])


class CommittedAttention:
    """One shared FlashInfer request for two independent sets of query rows; K/V is common."""
    def __init__(self,pool,query_count):
        import flashinfer
        self.workspace=torch.empty_like(pool.workspace)
        self.wrapper=flashinfer.BatchPrefillWithPagedKVCacheWrapper(self.workspace,kv_layout='NHD',backend='fa2')
        self.query_count=query_count
        self.last=None

    def plan(self,pool):
        if self.last==pool.count:
            return
        if pool.pending is None:
            raise RuntimeError('Expected ordinary frame transaction')
        active=pool.pending['active']
        assert active[-1][0]==pool.count
        pages=[p for idx,p in active[:-1]]
        specials=pool.count*pool.special
        pages+=list(range(pool.patch_pages,pool.patch_pages+math.ceil(specials/pool.patches)))
        data=[[0,self.query_count],[0,len(pages)],pages,[(specials-1)%pool.patches+1]]
        tensors=[torch.tensor(d,dtype=torch.int32,device=pool.device) for d in data]
        self.wrapper.plan(*tensors,pool.heads,pool.heads,pool.dim,pool.patches,causal=False,
                          pos_encoding_mode='NONE',q_data_type=pool.dtype,kv_data_type=pool.dtype)
        self.last=pool.count

    def run(self,pool,i,q):
        rows=q.transpose(1,2).reshape(-1,q.shape[1],q.shape[-1]).to(pool.dtype)
        return self.wrapper.run(rows.contiguous(),pool.pool[i],return_lse=True)


class GaugePath:
    def __init__(self,stream,base,commit_special,operators):
        self.stream=stream
        self.base=base
        self.commit_special=commit_special
        self.skipped=base.skipped
        self.operators=operators
        h,w=(size//16 for size in stream.low_hw)
        self.hw=h,w
        self.rows=witnesses(h,w,stream.owner.device)
        self.area=torch.zeros(len(self.rows),device=stream.owner.device)
        self.area[:-5]=math.log(h*w/(len(self.rows)-5))
        self.starts={}
        self.ends={}
        self.last_count=None
        self.history=None

    def begin(self,i,x):
        self.base.begin(i,x)
        if i in self.skipped:
            self.starts[i]=x[:,-1:].index_select(2,self.rows).contiguous()

    def finish(self,i,y):
        self.base.finish(i,y)
        if i in self.skipped:
            self.ends[i]=y[:,-1:].index_select(2,self.rows).contiguous()

    def setup(self):
        stream=self.stream
        pool=stream._paged
        if self.history is None:
            self.history=CommittedAttention(pool,2*len(self.rows))
        self.history.plan(pool)
        if self.last_count==stream._count:
            return
        agg=stream.owner._native.aggregator
        device=self.rows.device
        h,w=self.hw
        pos=agg.position_getter(1,h,w,device=device)+1
        pos=torch.cat((pos.new_zeros(1,5,2),pos),dim=1)
        self.spatial=pos.index_select(1,self.rows).expand(2,-1,-1).contiguous()
        rope=agg.rope3d(1,h,w,5,device=device,f_start=stream._count,f_end=stream._count+1)
        self.temporal=rope.index_select(-2,self.rows)
        self.last_count=stream._count

    def predict(self,i,x):
        if i in self.base.starts:
            self.setup()
            self.current=x.index_select(2,self.rows)
            self.endpoint=self.base.predict(i,x)
        prep,finish=self.operators[i]
        packed,q,k,v=prep(self.current,self.starts[i],self.spatial,self.temporal)
        hist,lse=self.history.run(self.stream._paged,i,q)
        self.current=finish(packed,q,k,v,hist,lse,self.area,self.ends[i])
        if i not in self.base.ends:
            return x
        chosen=self.current[:,:,:5] if self.commit_special else self.endpoint[:,:,:5]
        return torch.cat((chosen,self.endpoint[:,:,5:]),dim=2)


def install(model,name):
    if name not in ('write_448','control_448'):
        raise ValueError(name)
    install_dense(model,'temporal_all_448')
    agg=model._native.aggregator
    operators={}
    for i in tuple(range(5,11))+tuple(range(12,17))+tuple(range(18,23)):
        pair=partial(prepare_pair,agg.frame_blocks[i],agg.global_blocks[i])
        end=partial(finish_pair,agg.global_blocks[i])
        if model._compiled is not None:
            pair=torch.compile(pair,mode='reduce-overhead')
            end=torch.compile(end,mode='reduce-overhead')
        operators[i]=pair,end
    create=model.create_stream
    def start(owner,**kw):
        stream=create(**kw)
        stream.stage_transfer=GaugePath(stream,stream.stage_transfer,name=='write_448',operators)
        return stream
    model.create_stream=MethodType(start,model)
    return model
