"""Native dense writes, full prefix and token memory; thin only the sparse corrective branch's history reads."""
import math
import random
from types import MethodType

import torch

from sparse_recompute import install as install_sparse, make_cells
from gauge_path import CommittedAttention

DEN=8
WARMUP=64


class SampledPages:
    """Additional pages exist only for corrected layers and the post-prefix window."""
    def __init__(self, pool, layers, mode):
        self.layers=layers
        self.mode=mode
        self.rng=random.Random(20261204)
        if pool.patches!=576 or pool.special!=5 or pool.offload_kv:
            raise ValueError("Expected native GPU-resident 18x32 patch pages")
        self.cells=make_cells(18,32,DEN,pool.device)
        self.indices=self.cells.transpose(0,1).contiguous()
        self.width=pool.patches//DEN
        shape=(pool.patch_pages-pool.scale,2,self.width,pool.heads,pool.dim)
        self.store={l:torch.empty(shape,device=pool.device,dtype=pool.dtype) for l in layers}
        self.bytes=sum(t.numel()*t.element_size() for t in self.store.values())
        self.commits=0
        self.logical_ids={}

    def append(self,pool):
        index=pool.count
        if index<pool.scale:
            return
        page=pool.pending['page']
        dst=page-pool.scale
        if page<pool.scale:raise ValueError('Prefix physical page reused by post-prefix frame')
        phase=self.rng.randrange(DEN)
        if self.mode=='fixed':phase=DEN//2+(DEN//2-1)//2
        ids=self.indices[phase]
        for l in self.layers:
            # Post-RoPE K and V are already in the native page. One device operation
            # gathers BOTH into their final sidecar location, only when committing.
            torch.index_select(pool.pool[l][page],1,ids,out=self.store[l][dst])
        self.logical_ids[dst]=(index,phase)
        self.commits+=1


def describe(pool):
    assert pool.pending['active'][-1][0]==pool.count
    active=pool.pending['active'][:-1]
    prefix=[p for i,p in active if i<pool.scale]
    recent=[(i,p-pool.scale) for i,p in active if i>=pool.scale]
    specials=pool.count*pool.special
    anchors=prefix+list(range(pool.patch_pages,pool.patch_pages+math.ceil(specials/pool.patches)))
    return prefix,recent,specials,anchors


class SparseReader:
    def __init__(self,pool,num_queries):
        import flashinfer
        # Both partitions run sequentially on the same CUDA stream. Each
        # wrapper has its own integer schedule and shares only float scratch.
        self.workspace=torch.empty_like(pool.workspace)
        self.full=flashinfer.BatchPrefillWithPagedKVCacheWrapper(self.workspace,kv_layout='NHD',backend='fa2')
        self.thin=flashinfer.BatchPrefillWithPagedKVCacheWrapper(self.workspace,kv_layout='NHD',backend='fa2')
        self.merge=flashinfer.merge_state
        self.count=-1;self.q=num_queries

    def plan(self,pool):
        if pool.count==self.count:return
        _,post,specials,anchors=describe(pool)
        self.has_post=bool(post)
        small=pool.sampled_history
        def set_plan(wrapper,pages,last,page_size):
            args=([0,self.q],[0,len(pages)],pages,[last])
            t=[torch.tensor(a,dtype=torch.int32,device=pool.device) for a in args]
            wrapper.plan(*t,pool.heads,pool.heads,pool.dim,page_size,causal=False,pos_encoding_mode='NONE',
                         q_data_type=pool.dtype,kv_data_type=pool.dtype)
        set_plan(self.full,anchors,(specials-1)%pool.patches+1,pool.patches)
        if post:
            if any(small.logical_ids[p][0]!=i for i,p in post):
                raise ValueError('Auxiliary page contains a stale committed frame')
            set_plan(self.thin,[p for _,p in post],small.width,small.width)
        self.count=pool.count

    def run(self,pool,layer,q):
        q=q.transpose(1,2).reshape(-1,q.shape[1],q.shape[-1]).to(pool.dtype).contiguous()
        a,la=self.full.run(q,pool.pool[layer],return_lse=True)
        if not self.has_post:return a,la
        b,lb=self.thin.run(q,pool.sampled_history.store[layer],return_lse=True)
        # FlashInfer reports base-2 logsumexp; each sampled patch represents 8.
        return self.merge(a,la,b,lb+math.log2(DEN))


class InstrumentedHistory:
    def __init__(self,stream,mode):
        self.stream=stream;self.mode=mode
        self.reader=None;self.frame=0;self.last_clock=-1;self.read=-1
        self.events=[];self.profile=False
        self.nq=2*(72+5)
        self.stats=dict(mode=mode,measured_after_raw_warmup=WARMUP,measured_reads=0,measured_writes=0,
            profile_every_13th_measured_read=True,initial_anchor_count=8,
            supplemental_pool_bytes=0,active_supplemental_kv_peak_bytes=0,observed_live_gpu_alloc_peak_bytes=0,
            selected_phase=(5 if mode=='fixed' else 'draw once per post-prefix commit' if mode=='randphase' else 'all'),
            logical_tokens_exclude_current=True,layers={})
        stream.tracking_stats['sparse_history']=self.stats

    def close_events(self,force=False):
        pending=[]
        for start,end,stat in self.events:
            if not end.query():
                if not force:
                    pending.append((start,end,stat))
                    continue
                end.synchronize()
            stat['sample_gpu_ms'].append(start.elapsed_time(end))
        self.events=pending

    def plan(self,pool):
        if self.reader is None:
            self.reader=CommittedAttention(pool,self.nq) if self.mode=='dense' else SparseReader(pool,self.nq)
            if self.mode!='dense':
                self.stats['supplemental_pool_bytes']=pool.sampled_history.bytes
        self.reader.plan(pool)
        if pool.count!=self.last_clock:
            prefix,recent,specials,_=describe(pool)
            width=pool.patches if self.mode=='dense' else pool.patches//DEN
            self.tokens=len(prefix)*pool.patches+len(recent)*width+specials
            self.logical_dense=(len(prefix)+len(recent))*pool.patches+specials
            self.specials=specials;self.anchor=len(prefix)*pool.patches
            self.window_patches=len(recent)*width
            if self.mode!='dense':
                small=pool.sampled_history
                alive=len(recent)*width*len(small.store)*pool.heads*pool.dim*2*next(iter(small.store.values())).element_size()
                self.stats['active_supplemental_kv_peak_bytes']=max(alive,self.stats['active_supplemental_kv_peak_bytes'])
            self.last_clock=pool.count
        if self.frame>WARMUP and self.read!=self.frame:
            self.read=self.frame
            self.stats['measured_reads']+=1
            self.profile=self.stats['measured_reads']%13==1
            if self.profile:
                self.stats['observed_live_gpu_alloc_peak_bytes']=max(self.stats['observed_live_gpu_alloc_peak_bytes'],torch.cuda.memory_allocated())

    def run(self,pool,layer,q):
        if self.frame<=WARMUP:return self.reader.run(pool,layer,q)
        log=self.stats['layers'].setdefault(str(layer),dict(reads=0,logical_token_sum=0,dense_reference_sum=0,
            full_anchor_token_sum=0,postprefix_token_sum=0,special_token_sum=0,min_tokens=self.tokens,
            max_tokens=self.tokens,sample_gpu_ms=[]))
        log['reads']+=1;log['logical_token_sum']+=self.tokens;log['dense_reference_sum']+=self.logical_dense
        log['full_anchor_token_sum']+=self.anchor;log['postprefix_token_sum']+=self.window_patches
        log['special_token_sum']+=self.specials
        log['min_tokens']=min(log['min_tokens'],self.tokens);log['max_tokens']=max(log['max_tokens'],self.tokens)
        if not self.profile:return self.reader.run(pool,layer,q)
        begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        begin.record();out=self.reader.run(pool,layer,q);end.record()
        self.events.append((begin,end,log))
        return out


def install(model,name):
    mode=name.removesuffix('_512')
    if mode not in ('dense','fixed','randphase') or not name.endswith('_512'):raise ValueError(name)
    install_sparse(model,'uniform8_two_512')
    factory,create=model.cache_factory,model.create_stream
    if mode!='dense':
        def make_cache(**kwargs):
            pool=factory(**kwargs)
            layers=tuple(model._stream.stage_transfer.ops)
            small=SampledPages(pool,layers,mode);pool.sampled_history=small
            commit=pool.commit
            def committed():
                if pool.pending is None or len(pool.pending['written'])!=pool.layers:
                    raise RuntimeError('Cannot mirror an incomplete native commit')
                small.append(pool)
                commit()
            pool.commit=committed
            return pool
        model.cache_factory=make_cache
    def make_stream(owner,**kw):
        stream=create(**kw)
        monitor=InstrumentedHistory(stream,mode)
        stream.stage_transfer.history=monitor
        online,close=stream.online,stream.close
        def timed(x,*,persistent=True):
            # The benchmark already synchronizes each recorded frame. Flushing
            # previous sample events here does not wait for work on this frame.
            if monitor.events:monitor.close_events()
            monitor.frame+=1
            if monitor.frame>WARMUP and persistent:monitor.stats['measured_writes']+=1
            return online(x,persistent=persistent)
        def release():
            if monitor.events:monitor.close_events(force=True)
            close()
        stream.online=timed;stream.close=release
        return stream
    model.create_stream=MethodType(make_stream,model)
    return model
