"""Separate genuine native camera&history refreshes from dense-depth refreshes on read-only queries."""
from pathlib import Path
import json,time,sys,gc
import numpy as np
import torch,cv2
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'experiments/prefix_writer_round1'))
from prefix import Prefix
from write import attempt
from depth_risk import features as surface_features
from scipy.spatial.transform import Rotation
from run import get_inputs,run_one,Stream,Regional,load_model,DATA,dump,gpu_only
from metrics import teacher_scale,summarize_pose
OUT=ROOT/'outputs/write_value_round1/depth_refresh'
JOBS=[('kitti/03',192),('7scenes/office',192),('vbr/colosseo_train0_processed_aligned',320),('kitti/07',256),('7scenes/fire',256),('vbr/campus_train1_processed_aligned',384)]

@torch.inference_mode()
def one(model,src,seq,mode,dest):
    filename=dest/(mode+'.json')
    if filename.exists():return
    gpu_only();cv2.setRNGSeed(42);torch.manual_seed(42)
    meta,frames,commit,gt=src;s=Regional(model,'matching');model._stream=s;w=Prefix(s,'directwarp');previous_true=None;arr=[];depth=[];ks=[];dt=[];file_to_gpu=[];file_to_cpu=[];routes=[];eligible=[];numer=0;denom=1;flags=[];ordinal=0
    if mode=='periodic':
        ref=json.loads((dest/'support.json').read_text());numer=ref['selective_dpt_calls'];denom=ref['scheduled_camera_calls']
        # Only the comparator uses aggregate budget of the first pass, never its frame labels or any GT.
    strict=mode.startswith('half');planned=set();last_schedule=-1
    for i in range(len(frames)):
        if i in commit or i-last_schedule>=4:
            planned.add(i);last_schedule=i
    real_budget_events=sum(i>8 for i in planned)
    risk=[];block_used=0;last_true_raw=-1;ray_log=[];ray_scores=[];rng=np.random.default_rng(319)
    ray_modes=('half_lineage','half_cov','half_age','half_shuffled','half_true_lineage');native_ids=None;last_ids=None
    if mode in ray_modes:
        native_ids=torch.arange(288*512,device=model.device,dtype=torch.int32);last_ids=native_ids
    def budget(score,initial):
        nonlocal block_used
        med=np.median(risk[-16:]) if risk else initial;want=score>=med
        if mode=='half_inverse':want=not want
        size=min(4,real_budget_events-(len(risk)//4)*4);left=size-len(risk)%4;remain=size//2-block_used;want=remain>0 and (want or remain==left);block_used+=int(want)
        if left==1:block_used=0
        risk.append(score);return want
    def ray_selector(indices,kept,support):
        nonlocal last_ids
        donor_ids=native_ids if mode=='half_true_lineage' else last_ids;key=donor_ids[indices.reshape(-1)];visible=kept.reshape(-1)&(key>=0);last_ids=torch.where(visible,key,-1)
        n=key.numel();freq=torch.zeros((n+1,),device=key.device);freq.scatter_add_(0,torch.where(visible,key,n).long(),torch.ones_like(key,dtype=torch.float32));freq=freq[:-1];score=1-float(freq.sum().square()/(freq.square().sum().clamp_min(1.)*n));age=s.rid-last_true_raw
        actual=score
        if mode=='half_cov':actual=1.-support
        if mode=='half_age':actual=age
        if mode=='half_shuffled' and ray_scores:actual=ray_scores[-int(rng.integers(1,min(12,len(ray_scores))+1))]
        ray_scores.append(score);ray_log.append([s.rid,1.-score,support,age,actual]);return budget(actual,actual)

    learned=json.loads((ROOT/'outputs/write_value_round1/prefix/depth_risk.json').read_text())['models']
    def causal_selector(a,pred,coverage):
        nonlocal block_used
        old=a['depth'].reshape(288,512)[4::8,4::8].detach().float().cpu().numpy();k=a['K'].float().cpu().numpy();k2=pred['intrinsics'][-1].float().cpu().numpy()
        p0=a['c2w'];p1=pred['poses_c2w'][-1].float().cpu().numpy();T=np.linalg.solve(p1,p0);rel=np.linalg.norm(T[:3,3])/max(float(np.median(old)),1e-7)
        f=np.r_[1-coverage,np.log1p(max(1,s.rid-s.anchor_id)),Rotation.from_matrix(T[:3,:3]).magnitude(),rel,surface_features(old,k,p0,k2,p1)]
        head=learned['surface_only' if mode=='half_surface' else 'sweep'];v=f[head['columns']];score=float(np.clip((v-head['mean'])/head['sd'],-5,5)@head['coef']+head['bias'])
        return budget(score,head['lag4_median'])
    try:
        for i in range(len(frames)):
            torch.cuda.synchronize();file_start=time.perf_counter();fr=model.prepare(meta['images'][i]).to(model.device)
            c=i in commit;s.rid=i;heavy=(i in planned) if strict else (c or i-s.anchor_id>=4)
            torch.cuda.synchronize();tic=time.perf_counter()
            if heavy:
                if mode=='age4' or not s.ready or (mode=='writes' and not c) or i==8:
                    p=Stream.online(s,fr,persistent=c);kind='dense_write' if c else 'dense_read'
                    if p is not None:
                        s.anchor_update(fr,p);previous_true=s.anchor;last_true_raw=i;last_ids=native_ids
                        if c and mode!='age4':w.remember(p)
                else:
                    flag=True if mode=='native_heads' else None
                    if mode in ('halfperiod','half_true'):flag=ordinal%2==1
                    if mode in ('half_burst','half_burst_true'):
                        group=min(4,real_budget_events-(ordinal//4)*4);flag=ordinal%4>=group-group//2
                    if mode=='periodic':flag=((ordinal+1)*numer//denom!=ordinal*numer//denom)
                    ordinal+=1;eligible.append(i);w.frame=fr;p={};nfull=len(w.dpt)
                    threshold=.95 if mode=='support95' else .8
                    donor=previous_true if mode in ('true_donor','half_true','half_true_lineage','half_burst_true') else None
                    w.publish(p,persistent=c,force_dpt=flag,threshold=threshold,donor=donor,route_callback=causal_selector if mode in ('half_geom','half_surface','half_inverse') else None,ray_callback=ray_selector if mode in ray_modes else None)
                    isfull=len(w.dpt)>nfull;kind=('dense' if isfull else 'warp')+('_write' if c else '_read')
                    s.anchor_update(fr,p)
                    if isfull:previous_true=s.anchor;last_true_raw=i;last_ids=native_ids
                    flags.append(isfull)
            elif strict:
                p=attempt(s,fr);kind='match'
                if p is None:
                    p={};w.frame=fr;w.publish(p,persistent=False,force_dpt=False);kind='extra_camera_read'
            else:
                p=s.online(fr,persistent=False);kind='match' if s.tracked else 'fallback'
                if not s.tracked:previous_true=s.anchor;last_true_raw=i;last_ids=native_ids
            torch.cuda.synchronize();stop=time.perf_counter();dt.append(stop-tic);file_to_gpu.append(stop-file_start);routes.append(kind)
            if p is not None:
                host=[p[key].detach().cpu() for key in ('poses_c2w','pose_enc','intrinsics','depth','depth_conf')]
                del host
            file_to_cpu.append(time.perf_counter()-file_start)
            if p is not None:
                poses=p['poses_c2w'].reshape(-1,4,4).float().cpu().numpy();assert len(arr)==i+1-len(poses)
                arr.extend(poses.copy());depth.extend(p['depth'].reshape(-1,288,512)[:,4::8,4::8].float().cpu().numpy().copy());ks.extend(p['intrinsics'].reshape(-1,3,3).float().cpu().numpy().copy())
        assert s._count==sum(i<len(frames) for i in commit)
        if strict:assert len(flags)==real_budget_events and sum(flags)==real_budget_events//2,(mode,real_budget_events,len(flags),sum(flags))
    finally:s.close()
    p=np.array(arr);d=np.array(depth);ks=np.array(ks);sec=np.array(dt);assert np.isfinite(p).all() and np.isfinite(d).all() and np.all(d>0)
    if mode=='age4':ref,dep=p,d
    else:
        with np.load(dest/'age4.npz') as z:ref=z['poses'];dep=z['depth']
    same=[i for i in sorted(commit) if i<len(frames)];diff=float(np.abs(p[same]-ref[same]).max());assert diff<1.e-4,(seq,mode,diff)
    r=summarize_pose(p,gt,teacher_scale(ref,gt),native_poses=ref);hot=np.arange(len(d))>=32
    if mode=='native_heads':np.testing.assert_allclose(p,ref,atol=1.e-5);np.testing.assert_allclose(d,dep,atol=1.e-5)
    r.update(policy=mode,seq=seq,frames=len(p),fps=1/np.mean(sec[hot]),fps_file_to_device=1/np.mean(np.array(file_to_gpu)[hot]),fps_file_to_host=1/np.mean(np.array(file_to_cpu)[hot]),depth_delta_pct=float(100*np.mean(np.abs(d[hot]-dep[hot])/dep[hot])),counts={k:routes.count(k) for k in set(routes)},native_commit_pose_max_abs_error=diff,
             scheduled_camera_calls=len(flags),selective_dpt_calls=int(sum(flags)),dpt_calls=len([j for j in range(len(p)) if routes[j] in ('dense_write','dense_read','fallback')]),support=w.coverage,ancestry=ray_log,actual_dpt=w.dpt,periodic_rate_ref=[numer,denom] if mode=='periodic' else None)
    np.savez_compressed(dest/(mode+'.npz'),poses=p,depth=d,K=ks,actions=routes,sec=sec,sec_file_to_gpu=file_to_gpu,sec_file_to_host=file_to_cpu);dump(filename,r);gpu_only();print('DENSE',seq,mode,round(r['fps'],2),round(r['ate_local_sim3_m'],4),round(r['depth_delta_pct'],2),r['selective_dpt_calls'],r['scheduled_camera_calls'],flush=True)

def main():
    cv2.setNumThreads(2);torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    weights=ROOT/'weight/lingbot-map-v2-base-streaming';model=load_model(weights/'model_weights.pt',config=weights/'config.json',compile=True,depth=True,max_frames=1024,device='cuda')
    warm=json.loads((DATA/'kitti/07/manifest.json').read_text())['images'][:10];model.warmup(warm,output_device='cuda');gpu_only()
    for seq,n in JOBS:
        meta=json.loads((DATA/seq/'manifest.json').read_text());from lingbot_map2.utils.load_fn import uniform_keyframe_ids
        inputs=(meta,range(n),set(uniform_keyframe_ids(meta['frames'],prefix=8)),np.load(meta['gt'])[:n]);dest=OUT/'test'/seq.replace('/','-');dest.mkdir(parents=True,exist_ok=True)
        modes=['age4','native_heads','writes','support','periodic','support95','true_donor','halfperiod','half_surface','half_geom','half_inverse']
        if seq in ('7scenes/office','kitti/07','vbr/campus_train1_processed_aligned'):
            modes+=['half_true','half_lineage','half_cov','half_age','half_shuffled','half_true_lineage','half_burst','half_burst_true']
        for mode in modes:
            gc.collect();dump(OUT/'progress.json',dict(seq=seq,mode=mode));one(model,inputs,seq,mode,dest)
        del inputs
    gpu_only();(OUT/'GPU_done').touch();print('DEPTH_GPU_DONE',flush=True)
if __name__=='__main__':main()
