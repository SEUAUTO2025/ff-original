"""Repeated cheap writes under identical acquisition and reference policy; no GT inference features."""
import argparse,csv,json,math,os,sys,time
from pathlib import Path
import cv2
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
for rel in ('experiments/surface_budget','experiments/key4_refresh_value'):
    sys.path.insert(0,str(ROOT/rel))
from ling_exp import Regional,load_model
from lingbot_map2.aggregator.stream import Stream
from lingbot_map2.utils.load_fn import uniform_keyframe_ids
from metrics import summarize_pose, teacher_scale
from time_policy import gpu_processes
from write import Writer,attempt

OUT=ROOT/'outputs/write_value_round1/motion'
DATA=ROOT/'evaluation/lingbot2_vs_abot_20261130/data'
def dump(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False));tmp.replace(path)
def gpu_only():
    p=gpu_processes()
    if not p or any(int(line.split(',')[0])!=os.getpid() for line in p):raise RuntimeError(f'GPU ownership changed {p}')
def get_inputs(model,seq,n):
    m=json.loads((DATA/seq/'manifest.json').read_text())
    return (m,[model.prepare(im).to(model.device) for im in m['images'][:n]],
            set(uniform_keyframe_ids(m['frames'],prefix=8)),np.load(m['gt'])[:n])
@torch.inference_mode()
def run_one(model,seq,src,mode,dest,period,*,writer_factory=None,landmark_control=False):
    m,frames,commits,gt=src;n=len(frames)
    path=dest/f'{mode}.json'
    if path.exists():return
    gpu_only();cv2.setRNGSeed(42);torch.manual_seed(42)
    s=Regional(model,'matching');model._stream=s
    use_landmarks=mode=='landmarks' or landmark_control
    if use_landmarks:
        from landmarks import install_landmark_capture
        install_landmark_capture(s)
    has_memory=mode in ('echo','project','motion','landmarks','special','specialmotion')
    writer=Writer(s,'project' if mode=='landmarks' else mode) if has_memory else None
    if writer_factory is not None:
        writer=writer_factory(s)
        has_memory=True
    actions=[];pt=[];depth=[];Ks=[];elapsed=[];ordinal=0;physical_to_logical={}
    try:
        for i,fr in enumerate(frames):
            s.rid=i;c=i in commits
            do_cheap=c and i>=8 and ordinal%period!=0 and mode!='age4'
            torch.cuda.synchronize();start=time.perf_counter()
            if c and writer_factory is not None:
                writer.frame=fr
            if s._paged is not None and mode in ('clock','special','specialmotion'):
                pool=s._paged
                cutoff=s._count+1-pool.window
                while len(pool.active)>pool.scale:
                    physical,page=pool.active[pool.scale]
                    born=physical_to_logical[physical] if mode=='clock' else physical
                    if born>=cutoff:break
                    del pool.active[pool.scale];pool.free.append(page)
            if c and do_cheap:
                p=attempt(s,fr)
                if p is None:
                    p=Stream.online(s,fr,persistent=True)
                    if has_memory:writer.remember(p)
                    kind='failed_cheap_native'
                else:
                    kind='cheap'
                    if mode=='native_matched':Stream.online(s,fr,persistent=True)
                    elif has_memory:writer.publish(p)
                    elif mode=='clock':s._count+=1
                old=s.anchor;s.anchor_update(model.prepare(fr),p)
                if use_landmarks and kind=='cheap':
                    from landmarks import refine_anchor
                    refine_anchor(s,old,p['poses_c2w'][-1],s.anchor['gray'])
            elif c or i-s.anchor_id>=4:
                p=Stream.online(s,fr,persistent=c);kind='write' if c else 'refresh'
                if p is not None:
                    s.anchor_update(model.prepare(fr),p)
                    if c and has_memory:writer.remember(p)
            else:
                p=s.online(fr,persistent=False);kind='match' if s.tracked else 'fallback'
            if mode=='clock' and c and kind!='cheap' and p is not None:
                physical_to_logical[s._paged.count-1]=s._count-1
            torch.cuda.synchronize();elapsed.append(time.perf_counter()-start)
            actions.append(kind)
            if c and i>=8:ordinal+=1
            if p is not None:
                P=p['poses_c2w'].reshape(-1,4,4).float().cpu().numpy()
                D=p['depth'].reshape(-1,288,512)[:,4::8,4::8].float().cpu().numpy()
                K=p['intrinsics'].reshape(-1,3,3).float().cpu().numpy()
                assert len(pt)==i+1-len(P)
                pt.extend(P.copy());depth.extend(D.copy());Ks.extend(K.copy())
        expected=sum(i<n for i in commits)-(actions.count('cheap') if mode=='skip' else 0)
        assert s.frame_count==expected and len(pt)==n
    finally:
        if writer_factory is not None and hasattr(writer,'close'):writer.close()
        s.close()
    gpu_only()
    sec=np.asarray(elapsed);pt=np.asarray(pt);depth=np.asarray(depth);assert np.isfinite(pt).all() and np.isfinite(depth).all() and (depth>0).all()
    refname=dest/'age4.npz'
    if mode=='age4':ref,ref_depth=pt,depth
    else:
        with np.load(refname) as z:ref,ref_depth=z['poses'],z['depth']
    cut=min(32,n//3)
    def err(mask):return float((np.abs(depth[mask]-ref_depth[mask])/ref_depth[mask]).mean()*100) if mask.any() else None
    hot=np.arange(n)>=cut
    detail=summarize_pose(pt,gt,teacher_scale(ref,gt),native_poses=ref)
    detail.update(policy=mode,seq=seq,frames=n,prefix=8,skip_warmup=cut,period=period,fps=float(1/sec[hot].mean()),
                  mandatory_writes=sum(i<n for i in commits),neural_history_writes=sum(k in ('write','failed_cheap_native') or k=='cheap' and mode=='native_matched' for k in actions),
                  real_neural_forwards=sum(k in ('write','refresh','fallback','failed_cheap_native') or k=='cheap' and mode=='native_matched' for k in actions),
                  counts={k:actions.count(k) for k in set(actions)},depth_delta_pct=err(hot),
                  depth_delta_writes_pct=err(hot&np.isin(np.arange(n),list(commits))),
                  depth_delta_following_real_writes_pct=err(hot&(np.array(actions)=='write')))
    np.savez_compressed(dest/f'{mode}.npz',poses=pt,depth=depth,K=Ks,sec=sec,actions=actions)
    dump(path,detail)
    print('MOTION',seq,mode,round(detail['fps'],2),round(detail['ate_local_sim3_m'],4),round(detail['depth_delta_pct'],2),detail['counts'],flush=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--plan',type=Path,default=OUT/'plan.json')
    args=p.parse_args()
    torch.set_num_threads(2);cv2.setNumThreads(2);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    weight=ROOT/'weight/lingbot-map-v2-base-streaming'
    model=load_model(weight/'model_weights.pt',config=weight/'config.json',compile=True,depth=True,max_frames=1024,device='cuda')
    warm=json.loads((DATA/'kitti/07/manifest.json').read_text())['images'][:10]
    model.warmup(warm,output_device='cuda')
    jobs=json.loads(args.plan.read_text())['jobs']
    for job in jobs:
        seq=job['seq'];dest=OUT/job['split']/seq.replace('/','-');dest.mkdir(exist_ok=True,parents=True)
        src=get_inputs(model,seq,job['length'])
        for mode in job['modes']:
            dump(OUT/'progress.json',dict(seq=seq,mode=mode,split=job['split']))
            run_one(model,seq,src,mode,dest,job.get('period',2))
        del src
    dump(OUT/'progress.json',dict(phase='complete'))
if __name__=='__main__':main()
