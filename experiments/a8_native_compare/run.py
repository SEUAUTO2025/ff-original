"""Compare the complete network, original fixed Key4 and A8 relay on identical streams."""
from pathlib import Path
import sys, json, time, gc
import cv2
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/combined_round1'))
from run_combined import Regional,Stream,Tracker,load_model,DATA,uniform_keyframe_ids,dump,gpu_only
OUT=ROOT/'outputs/a8_native_compare'
CASES=('kitti/09','7scenes/pumpkin','vbr/colosseo_train0_processed_aligned')
ARMS=('native','key4','a8')
N=160
@torch.inference_mode()
def run(model,seq,manifest,policy,rep):
    dest=OUT/seq.replace('/','-')/f'r{rep}'
    dest.mkdir(exist_ok=True,parents=True)
    path=dest/(policy+'.npz')
    if path.exists(): return
    cv2.setRNGSeed(42)
    torch.manual_seed(42)
    stream=Regional(model,'matching')
    model._stream=stream
    tracker=None
    if policy=='a8':
        tracker=Tracker(stream,'stock_relay',False)
        stream.estimate=tracker.estimate
    schedule=set(uniform_keyframe_ids(manifest['frames'],prefix=8))
    poses=[];depths=[];intrinsics=[];times=[];actions=[]
    try:
        for i,source in enumerate(manifest['images'][:N]):
            stream.rid=i
            committed=i in schedule
            fixed=i<8 or i%4==3
            full=policy=='native' or committed or (fixed if policy=='key4' else i-stream.anchor_id>=8)
            torch.cuda.synchronize()
            t0=time.perf_counter()
            fr=model.prepare(source).to(model.device)
            torch.cuda.synchronize()
            t1=time.perf_counter()
            if full:
                p=Stream.online(stream,fr,persistent=committed)
                if p is not None and (policy=='a8' or (policy=='key4' and fixed)):
                    stream.anchor_update(fr,p)
                act='write' if committed else 'read'
            else:
                p=stream.online(fr,persistent=False)
                act='match' if stream.tracked else 'fallback'
            torch.cuda.synchronize()
            t2=time.perf_counter()
            if p is not None:
                host={k:p[k].detach().cpu() for k in ('poses_c2w','pose_enc','intrinsics','depth','depth_conf')}
            torch.cuda.synchronize()
            t3=time.perf_counter()
            if p is not None:
                poses.extend(host['poses_c2w'].reshape(-1,4,4).float().numpy().copy())
                depths.extend(host['depth'].reshape(-1,288,512)[:,4::8,4::8].float().numpy().copy())
                intrinsics.extend(host['intrinsics'].reshape(-1,3,3).float().numpy().copy())
            times.append([t1-t0,t2-t1,t3-t2]);actions.append(act)
        gpu_only()
        assert len(poses)==N and stream._count==sum(i<N for i in schedule)
    finally:
        stream.close()
        if tracker is not None: del stream.estimate;tracker.s=None
    P=np.array(poses);D=np.array(depths);K=np.array(intrinsics);T=np.array(times)
    assert np.isfinite(P).all() and np.isfinite(D).all() and (D>0).all()
    temp=path.with_suffix('.part.npz')
    np.savez_compressed(temp,poses=P,depth=D,K=K,times=T,actions=actions)
    temp.replace(path)
    hot=T[32:]
    print(seq,rep,policy,round(1/hot.sum(1).mean(),2),round(1/hot[:,1].mean(),2),flush=True)

def main():
    cv2.setNumThreads(2);torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    weight=ROOT/'weight/lingbot-map-v2-base-streaming'
    model=load_model(weight/'model_weights.pt',config=weight/'config.json',compile=True,depth=True,max_frames=1024,device='cuda')
    seed=json.loads((DATA/'kitti/07/manifest.json').read_text())['images'][:10]
    model.warmup(seed,output_device='cuda');gpu_only()
    for j,seq in enumerate(CASES):
        manifest=json.loads((DATA/seq/'manifest.json').read_text())
        for f in manifest['images'][:N]:Path(f).read_bytes()
        arms=ARMS[j:]+ARMS[:j]
        for rep,order in enumerate((arms,arms[::-1])):
            for policy in order:
                gc.collect();torch.cuda.empty_cache()
                run(model,seq,manifest,policy,rep)
    (OUT/'gpu_done').touch()
if __name__=='__main__':main()
