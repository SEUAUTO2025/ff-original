"""Fixed, motion-selected contiguous clips. Every arrival returns full camera and dense outputs."""
import argparse, gc, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
from lingbot_map2 import load_model
from lingbot_map2.utils.load_fn import uniform_keyframe_ids

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/lingbot2_target_speed'
EVAL=ROOT/'evaluation/lingbot2_vs_abot_20261130'
START={'kitti/09':640,'7scenes/office':256}
HELDOUT={'kitti/10':448,'7scenes/stairs':128}
KITCHEN={'7scenes/redkitchen':384}
# Fixed before selecting a neural-region candidate; use these only for its final check.
NEW_REGIONS={'kitti/05':960,'7scenes/fire':384,'7scenes/pumpkin':384}
LAST_ROOMS={'7scenes/chess':384,'7scenes/heads':384}
# Fixed using only manifest lengths; all four exclude the original 05/09/10 development locations.
ROAD_CONFIRM={'kitti/00':1135,'kitti/02':1165,'kitti/07':275,'kitti/08':1017}
WARM=64
LENGTH=256
LOADED_SOURCES={}

def run(model,policy,seq,start,rep,manifest_root=EVAL):
    dest=OUT/rep/policy/seq
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/'meta.json').exists():return
    manifest=json.loads((manifest_root/'data'/seq/'manifest.json').read_text())
    paths=manifest['images'][start-WARM:start+LENGTH]
    keys=set(uniform_keyframe_ids(manifest['frames'],prefix=8))
    poses=[];times=[];wall=[];depth=[];intrinsics=[];conf=[];ids=[]
    startup_seconds=prefix_seconds=full_wall_seconds=0.
    prefix_peak=None
    diagnostic_masks = {}
    routed_tiles=[]
    co_read=[]
    # Some optional attention wrappers own Python callables referring back to
    # their cache. Release unreachable pools from the preceding clip before
    # measuring this stream. This is outside all timers.
    gc.collect()
    torch.cuda.synchronize()
    idle_allocated=torch.cuda.memory_allocated()/2**30
    torch.cuda.reset_peak_memory_stats()
    with model.create_stream(output_device='cuda') as stream:
        for j,path in enumerate(paths):
            rid=start-WARM+j
            if j==WARM:torch.cuda.reset_peak_memory_stats()
            before=time.perf_counter()
            x=model.prepare(path).to('cuda')
            torch.cuda.synchronize()
            t=time.perf_counter()
            pred=stream.online(x,persistent=(j<8 or rid in keys))
            torch.cuda.synchronize()
            end=time.perf_counter()
            elapsed=end-t
            full_wall_seconds+=end-before
            if j<8:
                prefix_seconds+=elapsed
                if j==7:prefix_peak=torch.cuda.max_memory_allocated()/2**30
            if j<WARM:
                startup_seconds+=elapsed
            if j>=WARM:
                times.append(elapsed);wall.append(end-before)
                assert pred['depth'].numel()==288*512 and pred['depth_conf'].numel()==288*512
                poses.append(pred['poses_c2w'].reshape(4,4).float().cpu().numpy().copy())
                if manifest['dataset']=='7scenes' and (rid-start)%4==((rid-start)//4)%4:
                    depth.append(pred['depth'].reshape(288,512)[4::8,4::8].float().cpu().numpy().copy())
                    conf.append(pred['depth_conf'].reshape(288,512)[4::8,4::8].float().cpu().numpy().copy())
                    intrinsics.append(pred['intrinsics'].reshape(3,3).float().cpu().numpy().copy())
                    ids.append(rid)
                    if hasattr(stream,'coarse_depth_read'):
                        coarse=getattr(stream,'coarse_depth_read') if rid not in keys else None
                        coarse=pred['depth'] if coarse is None else coarse
                        co_read.append(torch.as_tensor(coarse).reshape(288,512)[4::8,4::8].float().cpu().numpy().copy())
                    if hasattr(stream,'selected'):
                        # This diagnostic is outside both inference timers.
                        active=np.zeros(48,dtype=bool)
                        if rid not in keys:
                            selected=torch.as_tensor(stream.selected).detach().cpu().numpy()
                            active[selected]=True
                        routed_tiles.append(active)
                    for key in ('repair_mask','warp_holes'):
                        if key in pred:
                            sampled=pred[key].reshape(288,512)[4::8,4::8].bool().cpu().numpy().copy()
                            if key not in diagnostic_masks:
                                diagnostic_masks[key]=[np.zeros_like(sampled) for _ in ids[:-1]]
                            diagnostic_masks[key].append(sampled)
                        elif key in diagnostic_masks:
                            diagnostic_masks[key].append(np.zeros((36,64),dtype=bool))
        extra=getattr(stream,'tracking_stats',{}).copy()
        peak=torch.cuda.max_memory_allocated()/2**30
        if hasattr(stream,'anchor_predictions'):
            np.savez(dest/'anchor_predictions.npz',**{k:v.float().cpu().numpy() for k,v in stream.anchor_predictions.items()})
    assert len(poses)==LENGTH and np.isfinite(poses).all()
    np.save(dest/'poses.npy',poses);np.savez(dest/'timing.npz',seconds=times,with_io=wall)
    if len(routed_tiles)==len(ids) and ids:diagnostic_masks['routed_tiles']=np.asarray(routed_tiles)
    if len(co_read)==len(ids) and ids:diagnostic_masks['same_pass_coarse']=np.asarray(co_read)
    if ids:np.savez(dest/'depth_samples.npz',ids=ids,depth=depth,intrinsics=intrinsics,confidence=conf,**diagnostic_masks)
    info=dict(policy=policy,sequence=seq,raw_ids=list(range(start,start+LENGTH)),warmup_start=start-WARM,
              commit_ids=sorted(i for i in keys if start<=i<start+LENGTH),frames=LENGTH,fps=LENGTH/sum(times),
              with_io_fps=LENGTH/sum(wall),p95_ms=float(np.percentile(times,95)*1000),
              peak_gib=peak,pre_stream_allocated_gib=idle_allocated,memory_protocol='collect_before_stream_v1',
              prefix_inference_seconds=prefix_seconds,prefix_peak_allocated_gib=prefix_peak,
              first_64_inference_seconds=startup_seconds,all_320_fps=(WARM+LENGTH)/(startup_seconds+sum(times)),
              all_320_with_io_fps=(WARM+LENGTH)/full_wall_seconds,
              tracking_stats=extra,tracking_stats_scope='warmup_and_measured',code_sha256=LOADED_SOURCES)
    (dest/'meta.json').write_text(json.dumps(info,indent=2))
    print(seq,policy,round(info['fps'],2),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('policy');p.add_argument('rep',default='paired1',nargs='?')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--heldout',action='store_true')
    mode.add_argument('--indoor-pair',action='store_true')
    mode.add_argument('--indoor-all',action='store_true')
    mode.add_argument('--kitchen',action='store_true')
    mode.add_argument('--region-suite', choices=['develop','confirm','all','newclips','lastrooms','eight','readheld','internaltest','roadconfirm'])
    args=p.parse_args()
    for source in Path(__file__).parent.glob('*.py'):
        LOADED_SOURCES[source.name]=hashlib.sha256(source.read_bytes()).hexdigest()
    torch.set_num_threads(4);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    folder=ROOT/'weight/lingbot-map-v2-base-streaming'
    model=load_model(folder/'model_weights.pt',config=folder/'config.json',compile=True,depth=True)
    if args.policy!='native':
        module,variant=args.policy.split('.',1)
        __import__(module).install(model,variant)
    with torch.inference_mode():
        paths=json.loads((EVAL/'data/kitti/09/manifest.json').read_text())['images'][560:574]
        for _ in range(2):
            with model.create_stream(output_device='cuda') as stream:
                for i,f in enumerate(paths):stream.online(model.prepare(f).to('cuda'),persistent=(i<=8 or i==12))
        del stream
        if args.region_suite:
            groups=[]
            manifest_root=EVAL
            if args.region_suite=='internaltest':
                from internal_test_data import BASE as official_inputs
                manifest_root=official_inputs
                groups.append(('internal_official',json.loads((official_inputs/'clips.json').read_text())))
            if args.region_suite=='roadconfirm':groups.append(('internal_road',ROAD_CONFIRM))
            if args.region_suite=='newclips':groups.append(('region_new',NEW_REGIONS))
            if args.region_suite=='lastrooms':groups.append(('region_last',LAST_ROOMS))
            if args.region_suite=='readheld':
                groups.extend([('region_new',{s:i for s,i in NEW_REGIONS.items() if s.startswith('7scenes/')}),
                               ('region_last',LAST_ROOMS)])
            if args.region_suite in ('develop','all','eight'):
                groups.append(('paired1', START))
            if args.region_suite in ('confirm','all','eight'):
                groups.extend([('heldout1', HELDOUT),('kitchen1', KITCHEN)])
            if args.region_suite=='eight':groups.append(('region_new',NEW_REGIONS))
            for split, seqs in groups:
                for scene, start in seqs.items():run(model,args.policy,scene,start,split,manifest_root)
        elif args.indoor_pair or args.indoor_all:
            run(model,args.policy,'7scenes/office',START['7scenes/office'],'paired1')
            run(model,args.policy,'7scenes/stairs',HELDOUT['7scenes/stairs'],'heldout1')
            if args.indoor_all:
                run(model,args.policy,'7scenes/redkitchen',KITCHEN['7scenes/redkitchen'],'kitchen1')
        else:
            starts=KITCHEN if args.kitchen else HELDOUT if args.heldout else START
            for seq,start in starts.items():run(model,args.policy,seq,start,args.rep)
if __name__=='__main__':main()
