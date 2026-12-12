"""Exclusive KITTI benchmarking. Run in a fresh process for each model/profile/age."""
import gc
import json
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from metric_relay import tracker
from metric_relay.data import open_sequence
from metric_relay.experiment import arguments, configure
from metric_relay.models import load_provider
from metric_relay.pose_fallback import VGGTMuFallback
from tools.benchmark import WARMUP, MEASURED, exclusive, measure


def peak():
    return {'allocated_mib':torch.cuda.max_memory_allocated()/2**20,
            'reserved_mib':torch.cuda.max_memory_reserved()/2**20}


def main():
    parser = arguments()
    parser.add_argument('--profile', choices=('base','e4'), required=True)
    args=parser.parse_args()
    cfg, key=configure(args)
    if args.sequences or args.max_frames or any('quantization' in opt for opt in
                                               [cfg['models'][key], cfg['pose_fallback']]):
        parser.error('Use unquantized KITTI 00 for both profiles')
    policy=tracker.Policy(**cfg['policy'])
    assert policy.anchor_age in (4,8) and not policy.parallel_refresh and policy.tracking_backend=='cuda_aligned'
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    props=torch.cuda.get_device_properties(0)
    uuid='GPU-'+str(props.uuid).removeprefix('GPU-')
    exclusive(uuid)
    args.output.mkdir(parents=True,exist_ok=False)
    graphs={}
    if args.profile=='e4':
        from metric_relay.e4_graphs import install
        install(graphs)
    data=open_sequence(cfg,'00',WARMUP+MEASURED)
    assert len(data)==WARMUP+MEASURED
    # Both profiles use the same decoded image order. All model inputs are
    # prepared by the original timing mode. Disk and PNG decoding are untimed.
    with ThreadPoolExecutor(max_workers=6) as pool:
        rgb_k=list(pool.map(data.frame,range(len(data))))
    data.frame=rgb_k.__getitem__
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    depth=load_provider(cfg['models'][key],'cuda')
    pose=VGGTMuFallback(cfg['pose_fallback'],'cuda')
    assert pose.model.cfg.steps==12 and depth.quantization is None and pose.quantization is None
    torch.cuda.synchronize()
    load_peak=peak()
    params={}
    for name,model in [('depth',depth.model),('pose',pose.model)]:
        params[name]={}
        for p in model.parameters():
            dtype=str(p.dtype)
            params[name][dtype]=params[name].get(dtype,0)+p.numel()
    rows=[]
    for repeat,timing in enumerate(['online','online','online','prepared']):
        exclusive(uuid)
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        relay=tracker.MetricRelay(depth,policy,pose)
        stats,trace=measure(relay,data,timing,uuid)
        del relay
        refresh=np.char.startswith(trace['actions'],'refresh')
        assert int(refresh.sum())==stats['depth_calls']==stats['pose_calls']
        ms=np.asarray(trace['seconds'],dtype=np.float64)*1000
        row=dict(profile=args.profile,model=key,gpu=props.name,gpu_uuid=uuid,anchor_age=policy.anchor_age,
                 sequence='00',warmup_frames=WARMUP,measured_frames=MEASURED,
                 frame_range=[WARMUP,WARMUP+MEASURED-1],repeat=repeat,timing=timing,
                 parallel=policy.parallel_refresh, tracking_backend=policy.tracking_backend,
                 parameter_dtypes=params,vggtmu_loop_steps=pose.model.cfg.steps,
                 refresh_ms=float(ms[refresh].mean()),refresh_p95_ms=float(np.percentile(ms[refresh],95)),
                 relay_ms=float(ms[~refresh].mean()),load_peak=load_peak,**stats)
        rows.append(row)
        np.savez_compressed(args.output/('trace%d.npz'%repeat),**trace)
        print(timing,repeat,'fps',round(row['fps'],3),'refresh',round(row['refresh_ms'],3),
              'calls',row['depth_calls'],'allocated',round(row['peak_allocated_mib'],1),flush=True)
    (args.output/'graphs.json').write_text(json.dumps(graphs,indent=2))
    (args.output/'results.json').write_text(json.dumps(rows,indent=2,allow_nan=False))

if __name__=='__main__':
    main()
