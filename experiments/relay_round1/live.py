"""Actual 512x288 LingBot timing, original native depth, true persistent writes and CPU pose/depth delivery."""
from pathlib import Path
import gc,hashlib,json,sys,time
import cv2,numpy as np,torch
from shared import ROOT,OUT as BASE,lk,pnp
OUT=BASE/'live'
sys.path.insert(0,str(ROOT/'experiments/motion_writer_round1'))
from run import Regional,load_model,gpu_only,DATA,dump
from lingbot_map2.aggregator.stream import Stream
from lingbot_map2.utils.load_fn import uniform_keyframe_ids
from metrics import summarize_pose,teacher_scale
CASES=[('test','kitti/08',320),('test','vbr/spagna_train0_processed_aligned',320),
       ('test','7scenes/chess',320),('diagnostic','kitti/02',768)]
ARMS=['fixed_direct','fixed_relay','fixed_equal','stock_direct','stock_relay']
def array_hash(a):
    return int.from_bytes(hashlib.blake2s(np.ascontiguousarray(a).view(np.uint8),digest_size=8).digest(),'little')

class Tracker:
    def __init__(self,s,arm,record,bank=None):
        self.s=s;self.arm=arm;self.bank=bank;self.record=record;self.anchor=-1
        self.prev=None;self.ids=None;self.last=None;self.events=[];self.used={}
    def estimate(self,old,cur,corners,points,k):
        s=self.s;i=s.rid;a=s.anchor_id
        if corners is None:return None
        xy=corners.reshape(-1,2)
        if self.anchor!=a:
            self.anchor=a;self.ids=np.arange(len(xy),dtype=int);self.last=xy;self.prev=old
        kind=self.arm.split('_')[1]
        if kind=='equal':
            assert self.bank is not None
            n=int(self.bank['corner_n'][i]);assert n==len(xy) and self.bank['anchor'][i]==a,(i,n,len(xy),a)
            ids=np.flatnonzero(np.unpackbits(self.bank['mask'][i])[:n]);source=old;q=xy[ids]
        elif kind=='relay':ids=self.ids;source=self.prev;q=self.last
        else:ids=np.arange(len(xy),dtype=int);source=old;q=xy
        # Persist the same original 3D point index across 2D updates. The memory writer and
        # source RGB/depth/K always belong to the genuine root. No matched depth sets new points.
        tic=time.perf_counter();uv,ok=lk(source,cur,q);valid=ids[ok];u=uv[ok]
        T,n=pnp(np.ascontiguousarray(points[valid]),np.ascontiguousarray(u),k,11283+i*37+a)
        if kind=='relay':self.ids,self.last,self.prev=valid,u,cur
        self.events.append((i,a,len(xy),len(ids),len(valid),n,int(T is not None),time.perf_counter()-tic))
        if self.record:self.used[i]=(a,len(xy),ids)
        return None if T is None else T.astype(np.float32,copy=False)

def prepared(m,seq):return json.loads((DATA/seq/'manifest.json').read_text())
def reading(dest,arm,H):return dest/f'{H}-{arm}'
def checks(directory):
    required=OUT/'plan.json'
    plan=json.loads(required.read_text())
    assert plan['cases']==[list(x) for x in CASES] and plan['arms']==ARMS
    return plan

@torch.inference_mode()
def one(model,seq,m,n,split,dest,H,arm,rep):
    stem=reading(dest,arm,H)
    meta=stem.with_suffix('.json');predfile=stem.with_suffix('.npz')
    if meta.exists():
        assert predfile.exists();return
    gpu_only();cv2.setRNGSeed(42);torch.manual_seed(42)
    bankfile=dest.parent/'r0'/f'mask-{H}.npz';fixed=arm.startswith('fixed');makebank=(rep==0 and arm=='fixed_relay')
    if arm=='fixed_equal':
        with np.load(bankfile) as z:bank={k:z[k] for k in ('mask','corner_n','anchor')}
    else:bank=None
    s=Regional(model,'matching');model._stream=s;s.refresh_on_failure=not fixed
    hook=Tracker(s,arm,makebank,bank);s.estimate=hook.estimate
    cids=set(uniform_keyframe_ids(m['frames'],prefix=8))
    frames=m['images'][:n];GT=np.load(m['gt'])[:n];poses=[];ds=[];ks=[];acts=[];times=[];hashes=[];refs=[];nfull=0;lastref=-1
    try:
        for i,path in enumerate(frames):
            s.rid=i;commit=i in cids;force=commit or i-s.anchor_id>=H
            torch.cuda.synchronize();t0=time.perf_counter()
            fr=model.prepare(path).to(model.device);torch.cuda.synchronize();t1=time.perf_counter()
            if force:
                p=Stream.online(s,fr,persistent=commit);kind='write' if commit else 'refresh'
                if p is not None:s.anchor_update(fr,p)
            else:
                p=s.online(fr,persistent=False);kind='match' if s.tracked else 'fallback'
            torch.cuda.synchronize();t2=time.perf_counter()
            if p is not None:
                # This is a real output transfer of the entire predicted depth and camera, not just the 36x64 archive.
                P=p['poses_c2w'].reshape(-1,4,4).float().cpu().numpy()
                full_depth=p['depth'].reshape(-1,288,512).float().cpu().numpy()
                K=p['intrinsics'].reshape(-1,3,3).float().cpu().numpy()
            torch.cuda.synchronize();t3=time.perf_counter()
            if p is not None:
                poses.extend(P.copy());ds.extend(full_depth[:,4::8,4::8].copy());ks.extend(K.copy())
                if force:
                    # Auditing outside timed region; check exact genuine anchor pose and sampled depth and actual landmark ids.
                    cs=s.anchor['corners'];xyz=s.anchor['xyz']
                    corners_sig=np.empty(0,dtype='f') if cs is None else cs.ravel()
                    xyz_sig=np.empty(0,dtype='f') if xyz is None else xyz.ravel()
                    h=array_hash(np.r_[P[-1].ravel(),K[-1].ravel(),full_depth[-1,4::8,4::8].ravel(),corners_sig,xyz_sig])
                    hashes.append([i,h])
            if p is not None and kind in ('write','refresh','fallback'):nfull+=1
            acts.append(kind);refs.append(s.anchor_id);times.append([t1-t0,t2-t1,t3-t2])
        assert len(poses)==n and s.frame_count==sum(x<n for x in cids),(len(poses),n,s.frame_count)
        if arm=='fixed_equal':assert all(e[3]==int(np.unpackbits(bank['mask'][e[0]]).sum()) for e in hook.events)
        stats={k:v for k,v in s.tracking_stats.items() if isinstance(v,(int,float))}
    finally:
        s.close()
        del s.estimate
        hook.s=None
    gpu_only();P=np.array(poses);Q=np.array(ds);K=np.array(ks);dt=np.array(times);a=np.array(acts);refs=np.array(refs)
    assert np.isfinite(P).all() and np.isfinite(Q).all() and (Q>0).all()
    if makebank:
        mask=np.zeros((n,75),np.uint8);corner_n=np.full(n,-1,'i4');an=corner_n.copy()
        for i,(anchor,cnum,ids) in hook.used.items():
            assert cnum<=600;bits=np.zeros(600,np.uint8);bits[ids]=1;mask[i]=np.packbits(bits);an[i]=anchor;corner_n[i]=cnum
        tmp=bankfile.with_suffix('.part.npz');np.savez_compressed(tmp,mask=mask,corner_n=corner_n,anchor=an);tmp.replace(bankfile)
    if fixed:
        # The baseline can be absent only for the first block of the balanced order.
        sigfile=dest.parent/'r0'/f'anchors-{H}.json'
        if sigfile.exists():assert json.loads(sigfile.read_text())==hashes,(seq,H,arm,'native anchor changed across fixed readers')
        else:dump(sigfile,hashes)
    ref=dest.parent/'r0'/'4-fixed_direct.npz'
    if arm=='fixed_direct' and H==4 and rep==0:R=P
    else:
        with np.load(ref) as z:R=z['poses']
    metrics=summarize_pose(P,GT,teacher_scale(R,GT),native_poses=R)
    hot=dt[32:];native=(a[32:]!='match')
    metrics.update(policy=arm,period=H,rep=rep,seq=seq,split=split,frames=n,skip_warmup=32,system_fps=1./np.mean(hot.sum(1)),
        pipeline_fps=1./np.mean(hot[:,1]),decode_upload_ms=np.mean(hot[:,0])*1.e3,model_tracking_ms=np.mean(hot[:,1])*1.e3,delivery_ms=np.mean(hot[:,2])*1.e3,
        full_after_prefix=nfull,ordinary_accept=int((a=='match').sum()),counts={k:int(np.sum(a==k)) for k in set(a)},tracking=stats,
        hot_native=int(native.sum()),peak_alloc_gib=torch.cuda.max_memory_allocated()/2**30)
    tmp=predfile.with_suffix('.part.npz');np.savez_compressed(tmp,poses=P,depth=Q,K=K,actions=a,refs=refs,times=dt,tracker=np.array(hook.events));tmp.replace(predfile)
    dump(meta,metrics);print('RELAY',seq,H,arm,rep,round(metrics['system_fps'],2),round(metrics['pipeline_fps'],2),metrics['counts'],flush=True)

def main():
    cv2.setNumThreads(2);torch.set_num_threads(2);torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    checks(OUT);w=ROOT/'weight/lingbot-map-v2-base-streaming';model=load_model(w/'model_weights.pt',config=w/'config.json',compile=True,depth=True,max_frames=1024,device='cuda')
    seed=prepared(model,'kitti/07')['images'][:12];model.warmup(seed,output_device='cuda')
    for split,seq,n in CASES:
        m=prepared(model,seq)
        # Warm the filesystem page cache identically for all conditions. Every timed run still opens, decodes, resizes and uploads each image.
        for p in m['images'][:n]:Path(p).read_bytes()
        jobs=[(H,arm) for H in (4,8) for arm in ARMS]
        for rep,order in enumerate((jobs,list(reversed(jobs)))):
            dest=OUT/seq.replace('/','-')/f'r{rep}';dest.mkdir(exist_ok=True,parents=True)
            for H,arm in order:
                dump(OUT/'progress.json',dict(seq=seq,rep=rep,period=H,policy=arm))
                gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                one(model,seq,m,n,split,dest,H,arm,rep)
    (OUT/'GPU_done').touch();dump(OUT/'progress.json',dict(status='GPU complete'))
if __name__=='__main__':main()
