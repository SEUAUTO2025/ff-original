"""Paired fixed-layout full-frame tests for three correction mechanisms."""
import argparse
import csv
import gc
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from stream_geo import OLD, OUT, ROOT, cache_path, keys, records, save
from campaign import configure
from campaign_stream import PrunedStream
from lingbot_map2 import load_model
from metrics import geometry_metrics, pose_metrics

ALL_ARMS=('native','shared','typed','context','state_dense','state_sparse')
CUTS={'cuts':[[6,6],[8,10]]}
CHECK=OUT.parent


class ContextMap:
    """The existing pruned stream applies each segment's correction through x @ map."""
    def __init__(self, weights):
        from context_map import apply_interval
        self.apply = apply_interval
        self.weights = weights

    def __rmatmul__(self, x):
        return self.apply(x,self.weights)


def move(value, device):
    if isinstance(value,dict): return {k:move(v,device) for k,v in value.items()}
    if isinstance(value,list): return [move(v,device) for v in value]
    if isinstance(value,tuple): return tuple(move(v,device) for v in value)
    if torch.is_tensor(value): return value.to(device)
    return value


def set_arm(model, arm):
    if arm=='native':
        configure(model)
        return ['native']
    static=arm if arm in ('shared','typed') else 'shared'
    files=[OLD/'maps'/f'06_06_{static}.pt',OLD/'maps'/f'08_10_{static}.pt']
    if arm.startswith('state_'):
        files[1]=CHECK/'state_refit'/f"{arm.removeprefix('state_')}.pt"
    plain={stage:torch.load(f,weights_only=True) for stage,f in zip((6,10),files)}
    configure(model,CUTS,plain)
    if arm=='context':
        file=CHECK/'maps.pt'
        data=torch.load(file,weights_only=True,map_location='cpu')['intervals']
        for stage,label in ((6,'6-6'),(10,'8-10')):
            model.pruning_maps[stage]=[ContextMap(move(data[label],'cuda'))]
        files=[file]
    return [f'{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}' for p in files]


def ground_truth(rec):
    with np.load(cache_path(rec)) as f:
        if 'boundaries' not in f:
            return f['poses'], None
        v,u,xyz,b=[f[k] for k in ('v','u','xyz','boundaries')]
        return f['poses'],[(v[a:z].astype(np.int64),u[a:z].astype(np.int64),xyz[a:z]) for a,z in zip(b[:-1],b[1:])]


@torch.inference_mode()
def run(model, frames, rec, geom, rep):
    selected=keys(rec)
    pos=rec['score_at']
    poses=[]; point=[]; seconds=[]; seen=0
    st=PrunedStream(model,output_device='cuda'); model._stream=st
    try:
        for i,x in enumerate(frames):
            torch.cuda.synchronize()
            start=time.perf_counter()
            pred=st.online(x,persistent=i in selected)
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            if i>=pos: seconds.append(elapsed)
            if pred is None: continue
            n=len(pred['poses_c2w'])
            if rep==0:
                poses.append(pred['poses_c2w'].cpu().numpy())
                if geom is not None:
                    for j in range(n):
                        if seen+j<pos: continue
                        v,u,_=geom[seen+j-pos]
                        z=pred['depth'][j].squeeze(-1)[v,u].float().cpu().numpy()
                        K=pred['intrinsics'][j].cpu().numpy()
                        point.append((np.stack((u,v,np.ones_like(u)),1) @ np.linalg.inv(K).T)*z[:,None])
            seen+=n
        assert seen==len(frames) and st.frame_count==len(selected) and len(seconds)==seen-pos
        output={'seconds':np.asarray(seconds)}
        if rep==0:
            output['poses']=np.concatenate(poses)
            if geom is not None:
                assert len(point)==seen-pos
                output['geometry']=geometry_metrics(point,geom)
        return output
    finally:
        st.close()
        gc.collect()
        torch.cuda.empty_cache()


def score():
    rows=[]
    for path in sorted((OUT/'runs').glob('*/*.json')):
        r=json.loads(path.read_text())
        if r.get('complete'): rows.append(r)
    if not rows:return
    all_keys=['arm','dataset','scene','index','rep','score_start','scored_frames','keys_before','keys_scored','ordinary_scored','ate','rpe_t','rpe_r','depth_abs_rel','point_nrmse','seconds','fps']
    with (OUT/'metrics.tmp').open('w') as f:
        writer=csv.DictWriter(f,all_keys,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    (OUT/'metrics.tmp').replace(OUT/'metrics.csv')
    scenes={r['index'] for r in rows if r['rep']==0}
    raw={(r['index'],r['arm']):r for r in rows if r['rep']==0}
    output=[]
    arms=[a for a in ALL_ARMS if all((i,a) in raw for i in scenes) and len(scenes)==6]
    for arm in arms:
        ratio={}
        for metric in ('ate','rpe_t','rpe_r','depth_abs_rel','point_nrmse'):
            vals=defaultdict(list)
            for i in scenes:
                a=raw[i,arm]; base=raw.get((i,'native'))
                if metric in a and base: vals[a['dataset']].append([a[metric],base[metric]])
            ratios=[np.mean(p,axis=0) for p in vals.values()]
            if ratios:ratio[metric]=float(np.mean([a/b for a,b in ratios]))
        single=[raw[i,arm] for i in scenes]
        speed=sum(r['scored_frames'] for r in single)/sum(r['seconds'] for r in single)
        output.append(dict(arm=arm,ratios=ratio,quality_passes=len(single),fps_first=speed))
    save(OUT/'summary.json',{'arms':output,'rows':len(rows),'units':'ratios to native aggregated within domain then equal over domains; raw units in metrics.csv'})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--arms',nargs='+',choices=ALL_ARMS,default=list(ALL_ARMS))
    parser.add_argument('--cases',nargs='+',type=int)
    parser.add_argument('--repeat',action='store_true',help='one reverse-order repetition on two scenes')
    args=parser.parse_args()
    assert (OUT/'gt_ready.json').is_file()
    target=ROOT/'weight/lingbot-map-v2-base-streaming'
    torch.set_num_threads(3); torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    model=load_model(target/'model_weights.pt',config=target/'config.json',compile=True,depth=True)
    cfg=model.config
    assert cfg.sliding_window==64 and cfg.scale_frames==8
    rowset=records()
    for pos,rec in enumerate(rowset):
        idx=rec['manifest_id']
        if args.cases and idx not in args.cases: continue
        labels=args.arms[pos%len(args.arms):]+args.arms[:pos%len(args.arms)]
        phases=[(0,labels)]
        if args.repeat and idx in (3,10):
            phases.append((1,list(reversed(labels))))
        gt,geom=ground_truth(rec)
        frames=None
        for rep,candidates in phases:
            for arm in candidates:
                dest=OUT/'runs'/f'{idx:02}'/f'{arm}_{rep}.json'
                if dest.exists():continue
                if frames is None:
                    frames=model.prepare(rec['images']).to('cuda')[0]
                    assert tuple(frames.shape)==(rec['frames'],3,288,512),frames.shape
                weights=set_arm(model,arm)
                print(idx,rec['dataset'],arm,rep,flush=True)
                save(OUT/'status.json',dict(active=True,case=idx,dataset=rec['dataset'],arm=arm,rep=rep))
                pred=run(model,frames,rec,geom,rep)
                elapsed=pred.pop('seconds')
                dest.parent.mkdir(exist_ok=True,parents=True)
                np.save(dest.with_suffix('.seconds.npy'),elapsed)
                metric={}
                if rep==0:
                    trajectory=pred.pop('poses')
                    assert trajectory.shape==(rec['frames'],4,4) and np.isfinite(trajectory).all()
                    metric.update(pose_metrics(trajectory[rec['score_at']:],gt))
                    if rec['dataset']=='kitti' and arm in ('native','shared'):
                        archive=(ROOT/'evaluation/lingbot2_vs_abot_20261130/results/kitti'/rec['scene']/'lingbot2'
                                 if arm=='native' else ROOT/'outputs/lingbot2_pruning_limit_resume/results/b08_06-06_08-10_shared_independent'/rec['scene'])
                        official=np.load(archive/'poses_raw.npy')[rec['input_ids'][rec['score_at']:]]
                        archive_metrics=pose_metrics(official,gt)
                        metric['archive_ate']=archive_metrics['ate']
                        metric['replay_ate_ratio_to_archive']=metric['ate']/archive_metrics['ate']
                        print('official replay check',idx,arm,metric['ate'],archive_metrics['ate'],flush=True)
                    metric.update(pred.pop('geometry',{}))
                    assert all(np.isfinite(v) and v>=0 for v in metric.values())
                    np.save(dest.with_suffix('.poses.npy'),trajectory)
                timed={'seconds':float(sum(elapsed)),'fps':float(len(elapsed)/sum(elapsed))}
                save(dest,dict(complete=True,index=idx,dataset=rec['dataset'],scene=rec['scene'],arm=arm,
                               rep=rep,scored_frames=len(elapsed),score_start=rec['score_start'],
                               keys_before=sum(i<rec['score_at'] for i in keys(rec)),
                               keys_scored=sum(i>=rec['score_at'] for i in keys(rec)),
                               ordinary_scored=sum(i not in keys(rec) for i in range(rec['score_at'],rec['frames'])),
                               weight_source=weights,**timed,**metric))
                score()
        del frames
        gc.collect()
        torch.cuda.empty_cache()
    save(OUT/'status.json',dict(active=False,phase='complete',selected=args.arms))
    score()


if __name__=='__main__':
    main()
