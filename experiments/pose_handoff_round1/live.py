"""Timed live test: temporal continuity at a neural/matching hand-off."""
from pathlib import Path
import time,sys,json,csv
import numpy as np,cv2,torch
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/write_value_round1/handoff/live'
sys.path.insert(0,str(ROOT/'experiments/motion_writer_round1'))
from run import get_inputs,dump,gpu_only
from write import attempt
from ling_exp import Regional,load_model
from lingbot_map2.aggregator.stream import Stream
from metrics import summarize_pose,teacher_scale
from handoff import register,adjust
from replay import mix
@torch.inference_mode()
def one(model,seq,src,dest,policy,rep):
    period,scheme=policy.split('-',1);period=int(period);f=dest/(('age4' if policy=='4-stock' else policy)+'.json')
    if f.exists():return
    _,frames,commits,GT=src;n=len(frames);ref_path=dest/'age4.npz' if rep==0 else dest.parent/'r0'/'age4.npz'
    if rep and not ref_path.exists():raise RuntimeError(ref_path)
    gpu_only();s=Regional(model,'matching');model._stream=s
    cv2.setRNGSeed(42);torch.manual_seed(42);previous=None;last=None;last2=None
    ps=[];D=[];Ks=[];actions=[];sec=[];discounts=0;extra=0
    sparse=scheme.startswith('clock_')
    if sparse:scheme=scheme.removeprefix('clock_')
    write_number=0;logical={}
    post=scheme.startswith('photo_') or scheme=='pnp_only'
    use_head=scheme in ('head','head_lag','head_only');head_buf={};prior_head=None;head_hook=None
    if use_head:
        def capture_camera(module,args,ret):head_buf['stages']=ret[0]
        head_hook=model._native.camera_head.register_forward_hook(capture_camera)
    geo=use_head or scheme in ('geo','reverse','axes','scalar_info');hook=scheme not in ('stock','ema','velocity')
    try:
        for i,fr in enumerate(frames):
            s.rid=i;c=i in commits
            force=c or i-s.anchor_id>=period
            torch.cuda.synchronize();st=time.perf_counter()
            cheap=c and i>=8 and sparse and write_number%2==1
            if sparse and s._paged is not None:
                cache=s._paged
                while len(cache.active)>cache.scale:
                    phys,page=cache.active[cache.scale]
                    if logical[phys]>=s._count+1-cache.window:break
                    del cache.active[cache.scale];cache.free.append(page)
            candidate=attempt(s,fr) if cheap else None
            if candidate is not None:
                raw=s.anchor['c2w'];p=candidate
                q=p['poses_c2w'].reshape(-1,4,4).cpu().numpy().copy()
                if hook or scheme=='velocity':q[-1]=previous@np.linalg.solve(raw,q[-1])
                s.anchor_update(model.prepare(fr),p);s._count+=1
                previous=q[-1].copy();action='cheap'
            elif force:
                tr=None
                if hook and not post and s.anchor is not None and i>=8 and not cheap:
                    extra+=1
                    plain=s.estimate
                    if geo:register(s)
                    try:tr=attempt(s,fr)
                    finally:s.estimate=plain
                p=Stream.online(s,fr,persistent=c)
                if p is not None:
                    if tr is not None:
                        bridge=previous@np.linalg.solve(s.anchor['c2w'],tr['poses_c2w'][-1].cpu().numpy())
                    source=s.anchor
                    s.anchor_update(model.prepare(fr),p)
                    q=p['poses_c2w'].reshape(-1,4,4).cpu().numpy().copy()
                    stages=None
                    if use_head:
                        stages=torch.stack([v[0,-1] for v in head_buf['stages']]).detach().float().cpu().numpy()
                    if tr is not None:
                        h=prior_head if scheme=='head_lag' else stages
                        q[-1]=adjust(bridge,q[-1],scheme,getattr(s,'bridge_points',None),h);discounts+=1
                    if post and source is not None and i>=8:
                        extra+=1
                        if scheme=='pnp_only':
                            T=s.estimate(source['gray'],s.anchor['gray'],source['corners'],source['xyz'],source['k'])
                            if T is not None:q[-1]=mix(previous@np.linalg.inv(T),q[-1],.5);discounts+=1
                        else:
                            from sparse_bridge import refine
                            q[-1],accepted=refine(source,s.anchor,previous,q[-1],scheme.removeprefix('photo_'))
                            discounts+=accepted
                    if scheme=='velocity' and last2 is not None:
                        pred=last@np.linalg.solve(last2,last)
                        q[-1]=mix(pred,q[-1],.5)
                    if use_head:prior_head=stages
                    previous=q[-1].copy()
                action=('failed_cheap' if cheap else 'write') if c else 'refresh'
                if c and sparse and p is not None:logical[s._paged.count-1]=s._count-1
            else:
                old=s.anchor['c2w'];p=s.online(fr,persistent=False)
                q=p['poses_c2w'].reshape(-1,4,4).cpu().numpy().copy()
                if s.tracked:
                    if hook or scheme=='velocity':q[-1]=previous@np.linalg.solve(old,q[-1])
                    action='match'
                else:
                    previous=q[-1].copy();action='fallback'
            if c and i>=8:write_number+=1
            if p is not None and scheme=='ema' and last is not None:q[-1]=mix(last,q[-1],.75)
            if p is not None:last2,last=last,q[-1].copy()
            torch.cuda.synchronize();sec.append(time.perf_counter()-st);actions.append(action)
            if p is not None:
                ps.extend(q);D.extend(p['depth'].reshape(-1,288,512)[:,4::8,4::8].float().cpu().numpy().copy());Ks.extend(p['intrinsics'].reshape(-1,3,3).float().cpu().numpy().copy())
        assert len(ps)==len(frames) and s.frame_count==sum(i<n for i in commits)
    finally:
        if head_hook is not None:head_hook.remove()
        s.close()
    gpu_only();P=np.array(ps);Q=np.array(D)
    if policy=='4-stock' and not rep:ref=P;dep=Q
    else:
        with np.load(ref_path) as b:ref=b['poses'];dep=b['depth']
    d=summarize_pose(P,GT,teacher_scale(ref,GT),native_poses=ref)
    d.update(policy=policy,seq=seq,frames=n,rep=rep,period=period,extra_match_attempts=extra,accepted_bridge=discounts,counts={a:actions.count(a) for a in set(actions)},fps=1./np.mean(sec[32:]),depth_teacher_pct=float((abs(Q[32:]-dep[32:])/dep[32:]).mean()*100))
    np.savez_compressed(f.with_suffix('.npz'),poses=P,depth=Q,K=Ks,sec=sec,actions=actions)
    dump(f,d);print('HANDOFF',seq,rep,policy,round(d['fps'],2),round(d['ate_common_m'],4),round(d['rpe_translation_m'],4),round(d['rpe_rotation_deg'],3),discounts,flush=True)
def main():
    cv2.setNumThreads(2);torch.set_num_threads(2);torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    w=ROOT/'weight/lingbot-map-v2-base-streaming'
    model=load_model(w/'model_weights.pt',config=w/'config.json',compile=True,depth=True,max_frames=1024,device='cuda')
    cfg=json.loads((OUT.parent/'locked.json').read_text())
    warm=get_inputs(model,'kitti/07',10)[0]['images'][:10];model.warmup(warm,output_device='cuda')
    for rep in (0,1):
        for scene in cfg['scenes']:
            src=get_inputs(model,scene,cfg['length'])
            base=OUT/scene.replace('/','-')/f'r{rep}';base.mkdir(parents=True,exist_ok=True)
            order=cfg['policies'] if not rep else cfg['repeat'][::-1]
            for pol in order:
                dump(OUT/'progress.json',dict(scene=scene,rep=rep,policy=pol));one(model,scene,src,base,pol,rep)
            (base/'finished').touch()
            del src
    (OUT.parent/'GPU_done').touch();dump(OUT/'progress.json',dict(complete=True))
if __name__=='__main__':main()
