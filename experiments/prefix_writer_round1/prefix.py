"""Each stored write has an explicit per-layer visibility mask; unread uninitialized pages stay hidden."""
import math
from pathlib import Path
import sys
import torch
import numpy as np
import triton
import triton.language as tl
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'experiments/motion_writer_round1'))
from write import Writer
from lingbot_map2.aggregator.base import unpack_tokens,finish_global
from lingbot_map2.aggregator.stream import prepare_global

CAMERA_MODES=('exactcamera','exactpose','exactwarp','directwarp','directwarp_all')
WARP=('exactwarp','directwarp','directwarp_all')
FULL=(1<<24)-1
GROUPS={name:sum(1<<i for i in range(a,b)) for name,a,b in [('shallow',0,8),('middle',8,16),('deep',16,24)]}

def masked(pool):
    if hasattr(pool,'visibility'):return
    import flashinfer
    pool.visibility={};wrappers=[];layer_wrappers={};last_key=None
    original_begin=pool.begin;original_run=pool.run
    def begin():
        nonlocal last_key
        original_begin(); layer_wrappers.clear()
        active=pool.pending['active'];partial=[(t,p,pool.visibility[t]) for t,p in active if t in pool.visibility and pool.visibility[t]!=FULL]
        if not partial:return
        tok=(pool.count+1)*pool.special
        spec=tuple(range(pool.patch_pages,pool.patch_pages+math.ceil(tok/pool.patches)))
        key=(tuple(active),tuple(partial),tok)
        if key==last_key:
            layer_wrappers.update(pool.prefix_last);return
        groups={}
        for layer in range(pool.layers):
            hidden=tuple(p for t,p,allowed in partial if not ((allowed>>layer)&1))
            if not hidden:continue
            groups.setdefault(hidden,[]).append(layer)
        while len(wrappers)<len(groups):
            wrappers.append(flashinfer.BatchPrefillWithPagedKVCacheWrapper(pool.workspace,kv_layout='NHD',backend='fa2'))
        for wrapper,(hidden,layers) in zip(wrappers,groups.items()):
            ids=[p for _,p in active if p not in hidden]+list(spec)
            ptrs=[torch.tensor(x,dtype=torch.int32) for x in ([0,pool.patches+pool.special],[0,len(ids)],ids,[tok%pool.patches or pool.patches])]
            wrapper.plan(*ptrs,pool.heads,pool.heads,pool.dim,pool.patches,causal=False,pos_encoding_mode='NONE',q_data_type=pool.dtype,kv_data_type=pool.dtype)
            layer_wrappers.update(dict.fromkeys(layers,wrapper))
        pool.prefix_last=dict(layer_wrappers);last_key=key
    def run(layer,q):
        if layer not in layer_wrappers:return original_run(layer,q)
        if layer not in pool.pending['written']: raise RuntimeError('query before append')
        return layer_wrappers[layer].run(q.contiguous(),pool.pool[layer])
    pool.begin=begin;pool.run=run

@triton.jit
def _remaining(ptr,phase,first:tl.constexpr,source,target,base:tl.constexpr):
    layer=tl.program_id(0)+first; bank=tl.program_id(1);j=tl.program_id(2)
    vec=tl.arange(0,1024);p=tl.load(ptr+layer).to(tl.pointer_type(tl.bfloat16))
    s=source*5+j;t=target*5+j
    a=((base+s//576)*2*576+bank*576+s%576)*1024
    b=((base+t//576)*2*576+bank*576+t%576)*1024
    value=tl.load(p+a+vec).to(tl.float32)
    if bank==0:
        h=2*(j*32+(vec%64)//2)
        value=value*tl.load(phase+h)+tl.where(vec%2==0,-1,1)*tl.load(phase+h+1)*tl.load(p+a+(vec^1)).to(tl.float32)
    tl.store(p+b+vec,value)

class Prefix(Writer):
    def __init__(self,stream,policy,gate=None):
        super().__init__(stream,'special');self.policy=policy;self.gate=gate;self.events=[];self.used=0;self.seen=0;self.coverage=[];self.dpt=[]
    def remember(self,p):
        super().remember(p);masked(self.s._paged)
    def choose(self,p):
        if self.policy.startswith('fixed'):return int(self.policy[5:])
        if self.policy=='onlysp8' or self.policy=='onlypatch8':return 8
        if self.policy=='onlysp24' or self.policy in CAMERA_MODES:return 24
        if self.policy=='burst':return (24,0,0)[self.seen%3]
        if self.policy=='spread':return (16,0)[self.seen%2]
        if self.policy=='random':return (16,0,0,16,0,16,16,0)[self.seen%8]
        if self.policy=='burst12':return (24,0)[self.seen%2]
        assert self.policy in ('gate','inverse')
        features=cheap_features(self.s,p)
        score=float((np.clip((features-self.gate['mean'])/self.gate['std'],-4,4)*self.gate['coef']).sum())
        want=(score>=self.gate['threshold'])==(self.policy=='gate')
        left=4-self.seen%4;remain=2-self.used
        if remain==left:want=True
        if remain==0:want=False
        self.used+=int(want)
        if left==1:self.used=0
        return 16 if want else 0
    def publish(self,p,*,persistent=True,force_dpt=None,threshold=.8,donor=None,route_callback=None,ray_callback=None):
        s=self.s;pool=s._paged;t=s._count;source=self.cur['t']
        if self.policy=='nativespecial':
            from lingbot_map2.aggregator.stream import Stream
            Stream.online(s,self.frame,persistent=True);pool.visibility[t]=0;self.events.append([s.rid,t,24]);self.seen+=1;return
        k=self.choose(p);self.seen+=1
        self.events.append([s.rid,t,k]);pool.begin()
        taps={}
        if k:
            m=s.model;agg=m._native.aggregator;compiled=m._compiled;torch.compiler.cudagraph_mark_step_begin()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                token,sp,tp=agg.embed(self.frame,t)
                for layer in range(k):
                    b=agg.global_blocks[layer]
                    f=agg.frame_blocks[layer](token.reshape(1,581,1024),pos=sp).reshape(1,1,581,1024)
                    packed,q,key,value=compiled[layer][0](f,tp) if compiled is not None else prepare_global(b,f,tp)
                    reshape=lambda kv:unpack_tokens(kv,1,581,5)[0,:,0].transpose(0,1).to(pool.dtype)
                    pool.write(layer,reshape(key),reshape(value))
                    if layer+1<k or self.policy in CAMERA_MODES:
                        output=pool.run(layer,q[0].transpose(0,1).to(pool.dtype))
                        token=unpack_tokens(compiled[layer][1](packed,output) if compiled is not None else finish_global(b,packed,output),1,581,5)
                        if self.policy in WARP and layer in (4,11,17,23):taps[layer]=torch.cat([f,token],-1)
        copy_start=0 if self.policy=='onlypatch8' else k
        if copy_start<24:
            phase=(self.phase(t)[:5]*self.phase(source)[:5].conj()).contiguous()
            _remaining[(24-copy_start,2,5)](self.pointers,torch.view_as_real(phase),copy_start,source,t,pool.patch_pages)
        visible=0 if self.policy in ('onlysp8','onlysp24') else (1<<k)-1
        if visible!=FULL:pool.visibility[t]=visible
        assert pool.pending['written']==set(range(k));pool.pending['written']=set(range(24))
        if persistent:pool.commit();s._count+=1
        else:
            assert self.policy in CAMERA_MODES and k==24
            pool.rollback()
        if self.policy in CAMERA_MODES:
            camera_input=torch.cat((f[:,:,:1],token[:,:,:1]),dim=-1)
            with torch.autocast('cuda',enabled=False): pose,new_camera=s.model._native.camera_head(camera_input.float(),s._camera)
            if persistent:s._camera=new_camera
            if self.policy!='exactcamera':
                from lingbot_map2.utils.pose_enc import decode_predictions
                pred=decode_predictions({'pose_enc':pose},(288,512),output_device=s.output_device)
                if self.policy=='exactpose':
                    p['poses_c2w']=pred['poses_c2w'];p['pose_enc']=torch.cat([pred['pose_enc'][:,:7],p['pose_enc'][:,7:]],-1)
                else:
                    from tracking import splat
                    a=s.anchor if donor is None else donor
                    refresh=force_dpt is True
                    if not refresh:
                        transform=torch.linalg.solve(pred['poses_c2w'][-1],torch.as_tensor(a['c2w'],device=s.model.device));K=pred['intrinsics'][-1]
                        projection=splat(a['point'],a['conf'],K,288,512,transform,a['depth'],return_source=ray_callback is not None)
                        d,c,cov=projection[:3];support=float((c>0).float().mean());self.coverage.append([s.rid,cov,support])
                        refresh=route_callback(a,pred,min(cov,support)) if route_callback is not None else force_dpt is None and min(cov,support)<threshold
                        if ray_callback is not None:refresh=ray_callback(projection[3],projection[4]&(c>0),min(cov,support))
                    if refresh:
                        with torch.autocast('cuda',enabled=False): d,c=s.model._native.depth_head([taps[j].float() for j in (4,11,17,23)],images=self.frame.float(),patch_start_idx=5)
                        self.dpt.append(s.rid)
                    p.update(pred);p['depth']=d.reshape(a['depth_shape']);p['depth_conf']=c.reshape(a['conf_shape'])
        else:
            s._camera=[{key:torch.cat((v,v[:,:,-1:]),dim=2) for key,v in b.items()} for b in s._camera]


def cheap_features(s,p):
    # Magnitude of the actual matched camera motion to its real current anchor, visibility support and depth spread.
    from scipy.spatial.transform import Rotation
    a=s.anchor;P=p['poses_c2w'][-1].reshape(4,4).float().cpu().numpy();rel=np.linalg.solve(a['c2w'],P)
    ds=p['depth'].reshape(288,512)[8::16,8::16].float().cpu().numpy();conf=p['depth_conf'].reshape(288,512)[8::16,8::16].float().cpu().numpy()
    z=np.median(ds);rot=Rotation.from_matrix(rel[:3,:3]).magnitude();tr=np.linalg.norm(rel[:3,3])/max(z,1e-8)
    return np.array([np.log1p(20*tr),np.log1p(12*rot),float((conf<=0).mean()),float(np.median(abs(ds-z))/max(z,1e-8)),np.log1p(s.rid-s.anchor_id)],float)
