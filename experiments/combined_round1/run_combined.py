"""Joint, causal 2D track relay and intermittent DPT at true Uniform320 writes."""
from pathlib import Path
import gc,hashlib,json,sys,time
import cv2,numpy as np,torch
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/write_value_round1/combined'
sys.path.insert(0,str(ROOT/'experiments/relay_round1'))
from live import Tracker,DATA,Regional,Stream,load_model,dump,gpu_only,uniform_keyframe_ids,summarize_pose,teacher_scale
sys.path.insert(0,str(ROOT/'experiments/prefix_writer_round1'))
from prefix import Prefix
from tracking import grayscale
from shared import lk
CASES=[('primary','kitti/09',448),('primary','7scenes/pumpkin',448),('primary','vbr/colosseo_train0_processed_aligned',448),
       ('transfer','kitti/05',384),('transfer','7scenes/heads',384),('transfer','vbr/ciampino_train1_processed_aligned',384)]
ARMS=['a4_direct','a8_direct','a8_relay','a4_direct_legacy','a4_direct_half','a8_direct_half','a8_relay_half']

def relay_to_write(track,fr):
    # The neural writer has already produced the true camera pose. Update only 2D correspondences
    # for the next ordinary frame; all original 3D landmarks and their IDs stay pinned to the genuine depth.
    s=track.s;a=s.anchor
    if a['corners'] is None:return 0
    if track.anchor!=s.anchor_id:
        root=a['corners'].reshape(-1,2);track.ids=np.arange(len(root));track.last=root;track.prev=a['gray'];track.anchor=s.anchor_id
    b=grayscale(fr);v,ok=lk(track.prev,b,track.last);track.ids=track.ids[ok];track.last=v[ok];track.prev=b
    return len(track.ids)

@torch.inference_mode()
def trial(model,seq,meta,n,split,arm,rep,dest):
    target=dest/(arm+'.json');out=target.with_suffix('.npz')
    if target.exists():
        assert out.exists();return
    H=int(arm.split('_')[0][1:]);relay='relay' in arm
    half=arm.endswith('_half') or arm.endswith('_legacy');legacy=arm.endswith('_legacy')
    cids=set(uniform_keyframe_ids(meta['frames'],prefix=8))
    frames=meta['images'][:n];gt=np.load(meta['gt'])[:n]
    cv2.setRNGSeed(42);torch.manual_seed(42);s=Regional(model,'matching');model._stream=s
    hook=Tracker(s,'stock_relay' if relay else 'stock_direct',False);s.estimate=hook.estimate
    w=Prefix(s,'directwarp') if half else None
    count=0;true_id=-1;last_camera=-1;poses=[];dep=[];ks=[];times=[];actions=[];epochs=[];ages=[];written=[]
    try:
        for i,pth in enumerate(frames):
            s.rid=i;c=i in cids;candidate=half and c and i>=8 and count%2==1
            due=(i-s.anchor_id>=H);truly_pinned=(s.anchor is None or s.anchor_id==true_id)
            if not legacy:assert truly_pinned,(i,s.anchor_id,true_id,arm)
            donor=-1 if s.anchor is None else s.anchor_id
            true_before=true_id;previous_camera=last_camera;src_depth=donor
            torch.cuda.synchronize();t0=time.perf_counter()
            fr=model.prepare(pth).to(model.device);torch.cuda.synchronize();t1=time.perf_counter()
            if candidate:
                assert w is not None and w.cur is not None and s.anchor is not None
                w.frame=fr;p={};old_count=len(w.dpt)
                # At the hard true-reference deadline, consume the dense tap of this same pass.
                # Else use the original directwarp visibility+positive-confidence .8 tests unchanged.
                cap=bool(not legacy and due)
                w.publish(p,persistent=True,force_dpt=True if cap else None,threshold=.8)
                fresh=len(w.dpt)>old_count;last_camera=i
                if fresh:
                    s.anchor_update(fr,p);true_id=i;kind='cap_dpt_write' if cap else 'coverage_dpt_write'
                elif legacy:s.anchor_update(fr,p);kind='warp_write'
                else:
                    if relay:relay_to_write(hook,fr)
                    kind='warp_write'
                written.append([i,src_depth,int(truly_pinned),int(cap),int(fresh)])
            elif c or due:
                p=Stream.online(s,fr,persistent=c);kind='dense_write' if c else 'dense_read'
                if p is not None:
                    s.anchor_update(fr,p);true_id=i;last_camera=i
                    if w is not None and c:w.remember(p)
            else:
                p=s.online(fr,persistent=False);kind='match' if s.tracked else 'fallback'
                if not s.tracked:true_id=i;last_camera=i
                if not legacy:assert i-true_before<H,(i,true_before,H)
            torch.cuda.synchronize();t2=time.perf_counter()
            if p is not None:
                # Return the full original geometry predictions to CPU on every frame; only archives are sampled.
                host={k:p[k].detach().cpu() for k in ('poses_c2w','pose_enc','intrinsics','depth','depth_conf')}
            torch.cuda.synchronize();t3=time.perf_counter()
            if p is not None:
                P=host['poses_c2w'].reshape(-1,4,4).float().numpy();D=host['depth'].reshape(-1,288,512).float().numpy();K=host['intrinsics'].reshape(-1,3,3).float().numpy()
                assert len(poses)==i+1-len(P)
                poses.extend(P.copy());dep.extend(D[:,4::8,4::8].copy());ks.extend(K.copy())
            if c and i>=8:count+=1
            actions.append(kind);ages.append((donor,true_before,previous_camera));epochs.append((s.anchor_id,true_id,last_camera));times.append([t1-t0,t2-t1,t3-t2])
        gpu_only();assert len(poses)==n and sum(i<n for i in cids)==s._count
        coverage=[] if w is None else list(w.coverage)
    finally:
        s.close();del s.estimate;hook.s=None
        if w is not None:w.s=None;w.cur=None;w.prev=None;w.frame=None
    pp=np.stack(poses);dd=np.stack(dep);K=np.stack(ks);dt=np.array(times);ep=np.array(epochs);age=np.array(ages);act=np.array(actions)
    assert np.isfinite(pp).all() and np.isfinite(dd).all() and (dd>0).all()
    ref=dest.parent/'r0'/'a4_direct.npz'
    if arm=='a4_direct' and rep==0:base=pp
    else:
        with np.load(ref) as z:base=z['poses']
    commits=np.array(sorted(i for i in cids if i<n))
    diff=float(abs(base[commits]-pp[commits]).max())
    assert diff<=1.e-4,(arm,seq,rep,diff,'native pose at actual permanent write diverged')
    m=summarize_pose(pp,gt,teacher_scale(base,gt),native_poses=base);hot=dt[32:];matched=(act=='match')|(act=='fallback')
    counts={k:int((act==k).sum()) for k in set(act)}
    dpt=sum(int((act==x).sum()) for x in ('dense_read','dense_write','fallback','cap_dpt_write','coverage_dpt_write'))-7 # prefix frames 0..7 emitted in one batch
    m.update(seq=seq,split=split,frames=n,policy=arm,rep=rep,H=H,native_commit_pose_diff=diff,system_fps=1./hot.sum(1).mean(),pipeline_fps=1./hot[:,1].mean(),
        decode_upload_ms=1.e3*hot[:,0].mean(),model_tracking_ms=1.e3*hot[:,1].mean(),delivery_ms=1.e3*hot[:,2].mean(),counts=counts,peak_alloc_gib=torch.cuda.max_memory_allocated()/2**30,
        write_opportunities=len(written),warp_success=int((act=='warp_write').sum()),dpt_forward_calls=dpt,permanent_writes=len(commits),
        ordinary_max_true_3d_age=int(np.max(np.arange(n)[matched]-age[matched,1])) if np.any(matched) else 0,ordinary_nongenuine_donor=int(np.sum(matched&(age[:,0]!=age[:,1]))),coverage=coverage)
    tmp=out.with_suffix('.part.npz');np.savez_compressed(tmp,poses=pp,depth=dd,K=K,times=dt,actions=act,pre_state=age,post_state=ep,writes=np.array(written).reshape(-1,5),tracker=np.array(hook.events));tmp.replace(out)
    dump(target,m);print('COMBINED',seq,arm,rep,round(m['system_fps'],2),round(m['pipeline_fps'],2),round(m['ate_common_m'],4),m['warp_success'],m['counts'],flush=True)

def main():
    used=[Path(__file__),ROOT/'experiments/prefix_writer_round1/prefix.py',ROOT/'experiments/relay_round1/shared.py',ROOT/'experiments/relay_round1/live.py',ROOT/'evaluation/lingbot2_target_speed/tracking.py']
    hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in used}
    provenance=OUT/'code_at_runtime.json'
    if provenance.exists():assert json.loads(provenance.read_text())==hashes,'source changed during measurement'
    else:dump(provenance,hashes)
    cv2.setNumThreads(2);torch.set_num_threads(2);torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    spec=json.loads((OUT/'plan.json').read_text());assert spec['cases']==[list(x) for x in CASES] and spec['arms']==ARMS
    weight=ROOT/'weight/lingbot-map-v2-base-streaming';model=load_model(weight/'model_weights.pt',config=weight/'config.json',compile=True,depth=True,max_frames=1024,device='cuda')
    seed=json.loads((DATA/'kitti/07/manifest.json').read_text())['images'][:10];model.warmup(seed,output_device='cuda');gpu_only()
    for split,seq,n in CASES:
        meta=json.loads((DATA/seq/'manifest.json').read_text());assert len(meta['images'])>=n
        for path in meta['images'][:n]:Path(path).read_bytes()
        for rep,order in enumerate((ARMS,list(reversed(ARMS)))):
            dest=OUT/seq.replace('/','-')/f'r{rep}';dest.mkdir(exist_ok=True,parents=True)
            for arm in order:
                dump(OUT/'progress.json',dict(seq=seq,arm=arm,rep=rep));gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                trial(model,seq,meta,n,split,arm,rep,dest)
    (OUT/'GPU_done').touch();dump(OUT/'progress.json',dict(status='gpu complete'))
if __name__=='__main__':main()
