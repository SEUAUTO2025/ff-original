"""Capture real read-only state from an already-paid full forward and publish it only at a scheduled write."""
from pathlib import Path
import sys,time,json,os
import numpy as np
import torch,cv2
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/motion_writer_round1'))
from run import DATA,Regional,Stream,load_model,dump,gpu_only,get_inputs,run_one
from write import Writer,attempt,_copy_pages
from metrics import summarize_pose,teacher_scale

OUT=ROOT/'outputs/write_value_round1/transaction'
JOBS=[('vbr/diag_train0_processed_aligned',800),('vbr/pincio_train0_processed_aligned',800),
      ('vbr/colosseo_train0_processed_aligned',800),('kitti/00',640),('7scenes/office',256)]
STAGE={'recent','recent_project','eligible_previous','early','rollback_native'}
class Stage:
    def __init__(self,s,upcoming,mode):
        self.s=s;self.upcoming=upcoming;self.mode=mode;self.ready=None;self.bank=None;self.stamp=None
        self.projector=Writer(s,'project');self.log=[];self.target=None;self.event=None
        def capture(head,args,result):
            # The most recent neural call owns the only free scratch page.
            self.ready=None;self.bank=None;self.stamp=None
            raw=s.rid
            if raw in upcoming:
                self.bank=result[1];self.stamp=raw
        self.hook=s.model._native.camera_head.register_forward_hook(capture)
    def on_pred(self,p,i):
        if self.stamp!=i:return
        assert self.bank is not None
        pool=self.s._paged
        self.ready=dict(raw=i,t=self.s._count,page=pool.free[-1],bank=self.bank)
        if self.mode=='recent_project':
            self.ready.update(K=p['intrinsics'][-1].reshape(3,3),
                pose=p['poses_c2w'][-1].reshape(4,4).float().cpu().numpy().copy())
        self.bank=None;self.stamp=None
    def remember(self,p):
        self.projector.remember(p)
        self.clear()
    def clear(self):
        self.ready=None;self.bank=None;self.stamp=None
    def check(self,T):
        a=self.ready
        if not a:return False
        s=self.s;pool=s._paged
        assert self.upcoming[a['raw']]==T and T-4<=a['raw']<T
        assert pool.pending is None and a['t']==s._count==pool.count
        assert a['page']==pool.free[-1] and a['page'] not in dict(pool.active).values()
        return True
    def publish(self,p,T):
        assert self.check(T)
        a=self.ready;s=self.s;pool=s._paged;t=pool.count;dst=a['page']
        if self.mode=='recent_project':
            pr=self.projector;orig=pr.cur;pr.cur=a
            try:idx=pr.correspond(p)
            finally:pr.cur=orig
            phase=pr.phase(t)[5:];angles=torch.view_as_real((phase*phase[idx].conj()).contiguous())
            if len(pool.free)>1:
                pool.free[-1],pool.free[-2]=pool.free[-2],pool.free[-1]
                dst=pool.free[-1]
                _copy_pages[(576,24,2)](pr.pointers,idx,angles,a['page'],dst,1024,1024,576)
            else:
                # A full 64-page ring can have only one spare. Gather before overwrite.
                for layer in pool.pool:
                    moved=layer[dst,:,idx].clone()
                    # Index single typed tensor first so the indexed patch dimension stays second.
                    if moved.shape[:2]!=(2,576):moved=layer[dst][:,idx].clone()
                    z=torch.view_as_complex(moved[0].float().reshape(576,16,32,2))
                    z=z*torch.view_as_complex(angles)[:,None]
                    moved[0]=torch.view_as_real(z).flatten(-2)
                    layer[dst].copy_(moved)
        # Special tokens already occupy invisible tail [t*5:(t+1)*5], unaffected by matches.
        assert all(next(iter(q.values())).shape[2]==t+1 for q in a['bank'])
        pool.pending=dict(page=dst,written=set(range(pool.layers)))
        pool.commit();s._count+=1;s._camera=a['bank']
        self.log.append(dict(source=a['raw'],target=T,lag=T-a['raw'],logical=t))
        self.clear()
    def close(self):self.hook.remove()
def expected(meta,commits,n):
    possible=sorted(i for i in commits if i>=8)
    cheap=set(possible[1::2])
    # Use the original metadata schedule including a final target outside this benchmark's prefix.
    full=sorted(commits)
    upcoming={}
    for t in cheap:
        if t>=n:continue
        prev=full[full.index(t)-1]
        for i in range(max(prev+1,t-4),t):upcoming[i]=t
    return cheap,upcoming
@torch.inference_mode()
def run_stage(model,seq,src,mode,dest):
    path=dest/(mode+'.json')
    if path.exists():return
    m,frames,commits,gt=src;n=len(frames);cheap,upcoming=expected(m,commits,n)
    gpu_only();cv2.setRNGSeed(42);torch.manual_seed(42)
    s=Regional(model,'matching');model._stream=s
    stage=Stage(s,upcoming,mode)
    torch.cuda.reset_peak_memory_stats()
    acts=[];poses=[];ds=[];ks=[];elapsed=[];events=[];early=None;neural=0
    try:
        for i,fr in enumerate(frames):
            c=i in commits;s.rid=i
            torch.cuda.synchronize();start=time.perf_counter()
            p=None
            if mode=='early' and early is not None and early['target']==i:
                p=attempt(s,fr)
                if p is None:p=Stream.online(s,fr,persistent=False);neural+=1;kind='early_target_failed_readonly'
                else:kind='early_target_matched'
                s.anchor_update(model.prepare(fr),p)
                events.append(early);early=None
            elif i in cheap and stage.check(i):
                p=attempt(s,fr)
                if p is None:
                    p=Stream.online(s,fr,persistent=True);neural+=1;stage.remember(p);kind='failed_cheap_native'
                else:
                    src_id=stage.ready['raw'];logical=stage.ready['t']
                    if mode=='eligible_previous':
                        stage.projector.publish(p);stage.clear()
                    elif mode=='rollback_native':
                        Stream.online(s,fr,persistent=True);neural+=1;stage.clear()
                    elif mode in ('recent','recent_project'):
                        stage.publish(p,i)
                    else:raise ValueError(mode)
                    events.append(dict(source=src_id,target=i,lag=i-src_id,logical=logical))
                    kind='cheap'
                s.anchor_update(model.prepare(fr),p)
            elif c or i-s.anchor_id>=4:
                do_early=mode=='early' and not c and i in upcoming and early is None
                p=Stream.online(s,fr,persistent=c or do_early);neural+=1
                if c:
                    kind='missing_donor_native' if i in cheap else 'write'
                    if p is not None:stage.remember(p)
                elif do_early:
                    early=dict(source=i,target=upcoming[i],lag=upcoming[i]-i,logical=s._count-1)
                    kind='early_commit';stage.remember(p)
                else:kind='refresh';stage.on_pred(p,i)
                if p is not None:s.anchor_update(model.prepare(fr),p)
            else:
                p=s.online(fr,persistent=False);kind='match' if s.tracked else 'fallback'
                if not s.tracked:
                    neural+=1
                    if mode=='early' and i in upcoming and early is None:
                        # The already-computed fallback is read-only. Publish immediately: no second model.
                        stage.on_pred(p,i)
                        t=upcoming[i];stage.publish(p,t)
                        early=dict(source=i,target=t,lag=t-i,logical=s._count-1)
                        kind='early_fallback_commit'
                    else:stage.on_pred(p,i)
            torch.cuda.synchronize();elapsed.append(time.perf_counter()-start);acts.append(kind)
            if p is not None:
                P=p['poses_c2w'].reshape(-1,4,4).float().cpu().numpy()
                D=p['depth'].reshape(-1,288,512)[:,4::8,4::8].float().cpu().numpy()
                K=p['intrinsics'].reshape(-1,3,3).float().cpu().numpy()
                assert len(poses)==i+1-len(P)
                poses.extend(P.copy());ds.extend(D.copy());ks.extend(K.copy())
        assert len(poses)==n and s.frame_count==sum(x<n for x in commits) and early is None
    finally:stage.close();s.close()
    gpu_only();P=np.stack(poses);depth=np.stack(ds);assert np.isfinite(P).all() and np.isfinite(depth).all()
    with np.load(dest/'age4.npz') as z: ref=z['poses'];rd=z['depth']
    cut=min(32,n//3);hot=np.arange(n)>=cut;a=np.array(acts);dt=np.array(elapsed)
    err=lambda mask:float((abs(depth[mask]-rd[mask])/rd[mask]).mean()*100) if mask.any() else None
    d=summarize_pose(P,gt,teacher_scale(ref,gt),native_poses=ref)
    d.update(policy=mode,seq=seq,frames=n,period=2,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,skip_warmup=cut,fps=float(1/dt[hot].mean()),real_neural_forwards=neural,
        counts={k:acts.count(k) for k in set(acts)},depth_delta_pct=err(hot),eligible_required=sum(x<n for x in cheap),
        mandatory_writes=sum(x<n for x in commits),neural_history_writes=neural,staged_success=len(events),events=events,
        frame_list_sha256=m['frame_list_sha256'],depth_delta_writes_pct=err(hot&np.isin(np.arange(n),list(commits))),depth_delta_following_real_writes_pct=err(hot&np.isin(a,['write','missing_donor_native'])))
    # Count true native-persistent computations separately from cheap publications and ordinary native readouts.
    d['neural_history_writes']=sum(acts.count(k) for k in ('write','missing_donor_native','early_commit','failed_cheap_native','early_fallback_commit'))+(acts.count('cheap') if mode=='rollback_native' else 0)
    np.savez_compressed(dest/(mode+'.npz'),poses=P,depth=depth,K=np.stack(ks),sec=dt,actions=acts)
    dump(path,d)
    print('STAGE',seq,mode,round(d['fps'],2),round(d['ate_common_m'],4),round(d['depth_delta_pct'],2),len(events),flush=True)
def main():
    torch.set_num_threads(2);cv2.setNumThreads(2);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    w=ROOT/'weight/lingbot-map-v2-base-streaming'
    m=load_model(w/'model_weights.pt',config=w/'config.json',compile=True,depth=True,max_frames=1024,device='cuda')
    warm=json.loads((DATA/'kitti/07/manifest.json').read_text())['images'][:10]
    print('WARM',flush=True);m.warmup(warm,output_device='cuda')
    controls=['age4','native_matched','skip','clock','project']
    for j,(seq,n) in enumerate(JOBS):
        dest=OUT/seq.replace('/','-');dest.mkdir(exist_ok=True)
        src=get_inputs(m,seq,n)
        modes=controls+['rollback_native','eligible_previous','recent','recent_project','early']
        if seq.startswith('7scenes'):modes=['age4','recent','early']
        for mode in modes:
            dump(OUT/'progress.json',dict(sequence=seq,mode=mode,frames=n))
            if mode in STAGE:run_stage(m,seq,src,mode,dest)
            else:run_one(m,seq,src,mode,dest,2)
        # When matched native target always has a donor, the scratch-only policy must be exactly equivalent to control.
        if 'rollback_native' in modes:
            rr=json.loads((dest/'rollback_native.json').read_text());base=json.loads((dest/'native_matched.json').read_text())
            with np.load(dest/'rollback_native.npz') as A,np.load(dest/'native_matched.npz') as B:
                same=bool(np.array_equal(A['poses'],B['poses']) and np.array_equal(A['depth'],B['depth']))
                dump(dest/'shadow_validation.json',dict(bitwise_all_poses_and_sampled_depth=same,missing=rr['counts'].get('missing_donor_native',0)))
                if rr['counts'].get('missing_donor_native',0)==0:assert same
        del src
    (OUT/'GPU_done').touch()
    print('TRANSACTION_GPU_DONE',flush=True)
if __name__=='__main__':main()
