"""Serial GPU queue, reusable trajectory audit, unified scoring and PPT-ready exports."""
import csv
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from score import score, dump

HERE=Path(__file__).resolve().parent
MODELS=['abot','lingbot2']
COLORS={'abot':'#2166ac','lingbot2':'#d73027'}
PROTO={
 'version':'lingbot2-abot-shared-v1',
 'datasets':{'kitti':'00-10 full image_2 sequences, supplied cam0 GT convention unchanged',
             'vbr':'7 processed_aligned full sequences; no interpolation',
             '7scenes':'all seven scenes seq-01, full sequence; not official relocalization TestSplit'},
 'pose':'same scorer for both: one sequence Sim(3), translation ATE RMSE; adjacent-frame RPE translation RMSE metres and rotation RMSE degrees after same alignment',
 'dense':{'frames':'every 5th frame after ALL frames inferred', 'source_rgb_roi':'x=4:636:4, y=64:416:4 in original 640x480 pixels',
          'correspondence':'nearest sample of each native local point map at same original RGB pixel centers',
          'gt':'Kinect depth registered to RGB using ABot published extrinsics; RGB fx=fy=525,cx=320,cy=240; valid depth 0.001..10m; no prediction-confidence threshold',
          'voxel_m':4/512,'main_alignment':'paired world-point Umeyama Sim(3), voxel centroids, rigid point-to-point ICP max20 iterations threshold0.1m, deterministic max100k fitting points',
          'secondary_alignment':'pose-trajectory Sim(3) only, no independent geometry fitting',
          'cd':'mean of mean prediction-to-GT and GT-to-prediction nearest-neighbour distances; unsquared metres',
          'f1_thresholds_m':[.05,.25], 'f1_unit':'percent',
          'notice':'shared sampled-ROI protocol; do not mix with old full-resolution dense scalar metrics',
          'preview_only':'PNG uses shared GT 0.5%-99.5% bounds plus8% margin; metrics and PLY remain untrimmed'},
 'efficiency':{'scope':'each sequence first min(N,512) inputs, first64 excluded; dataset macro FPS and pooled FPS both saved',
               'branches':'all native geometry/pose/confidence heads ON, even for trajectory-only datasets',
               'time':'CUDA synchronize, wall-clock streaming forward; inputs resident GPU and outputs stay on GPU; excludes disk IO, host transfers, exports, model loading and initial compile',
               'memory':'max PyTorch allocated/reserved during measured forwards, includes weights/native state/CUDA graphs; not nvidia-smi total',
               'warmup':'LingBot2 disposable native compile warmup then continuous sequence; both discard first64 in main pass',
               'isolation':'one GPU worker at a time, GPU0 RTX PRO6000 Blackwell'},
 'native_settings':{'abot':'original 36 blocks, 504x280, 12-frame history, BF16, FlashInfer and CUDA RoPE, no loop closure',
                    'lingbot2':'Base Streaming without GCR, 512x288, prefix8/window64, official Uniform320 based on COMPLETE sequence length; predicts every frame; compiled BF16 backbone and FP32 heads'},
 'comparison':'same images/GT/scoring/output coverage; native resolutions and memory policies differ by model and are disclosed, not a controlled architecture ablation',
 'reuse':'ABot KITTI/VBR full raw poses reused only after GT/coverage verification; all metrics recalculated; old speed/memory not reused',
 'artifacts':['raw/aligned/GT poses npy and standard TUM xyzw','PNG300dpi and SVG trajectories','RGB PLY point clouds in raw, trajectory-aligned and geometry-ICP frames','per-frame sampled local point/confidence npz','per-sequence JSON, summary CSV/JSON','logs, frame manifests, weights SHA256, source versions']}


def checked_worker(model,manifest,out,limit=0,speed=False):
    if (out/'inference.json').exists(): return
    if out.exists():
        out.rename(out.with_name(out.name+'.partial-'+str(time.time_ns())))
    out.mkdir(parents=True)
    args=['bash',str(HERE/'run_worker.sh'),model,'--manifest',str(manifest),'--output',str(out)]
    if limit: args+=['--limit',str(limit)]
    if speed: args+=['--speed-only']
    with (out/'worker.log').open('w') as log:
        subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=4*3600)


def comparison_plot(root,m):
    paths=[root/model/'poses_aligned.npy' for model in MODELS]
    if not all(p.exists() for p in paths): return
    gt=np.load(m['gt']);pred={model:np.load(p) for model,p in zip(MODELS,paths)}
    fig=plt.figure(figsize=(14,6));ax=fig.add_subplot(121);ax3=fig.add_subplot(122,projection='3d')
    ax.plot(gt[:,0,3],gt[:,2,3],color='black',label='GT',lw=1.5)
    ax3.plot(*gt[:,:3,3].T,color='black',label='GT',lw=1.5)
    for model,p in pred.items():
        ax.plot(p[:,0,3],p[:,2,3],color=COLORS[model],label=model,lw=1)
        ax3.plot(*p[:,:3,3].T,color=COLORS[model],label=model,lw=1)
    ax.axis('equal');ax.set(xlabel='X (m)',ylabel='Z (m)');ax.legend()
    ax3.set(xlabel='X (m)',ylabel='Y (m)',zlabel='Z (m)');ax3.legend()
    bounds=np.ptp(np.concatenate([gt[:,:3,3],*[p[:,:3,3] for p in pred.values()]]),axis=0)
    ax3.set_box_aspect(np.maximum(bounds,1e-2))
    fig.suptitle(f'{m["dataset"]} / {m["scene"]} | sequence Sim(3), no loop closure')
    for ext in ['png','svg']: fig.savefig(root/f'comparison_trajectory.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)


def aggregate(records,failures):
    rows=[];groups={};completed=0;eff_done=0
    for m in records:
        for model in MODELS:
            out=HERE/'results'/m['dataset']/m['scene']/model
            row={'dataset':m['dataset'],'scene':m['scene'],'model':model,'frames':m['frames']}
            if (out/'metrics.json').exists():
                v=json.loads((out/'metrics.json').read_text());row.update(v['pose']);completed+=1
                if 'dense' in v:
                    row.update(v['dense']['geometry_sim3_icp'])
                    row.update({'pose_aligned_'+k:x for k,x in v['dense']['trajectory_sim3_only'].items()})
            speed=out/'efficiency.json'
            if not speed.exists(): speed=out.parent/(model+'_efficiency')/'efficiency.json'
            if speed.exists():
                e=json.loads(speed.read_text());eff_done+=1
                for k in ['fps','latency_p50_ms','latency_p90_ms','peak_allocated_gib','peak_reserved_gib']:row[k]=e[k]
                row['efficiency_frames']=e['frames'];row['efficiency_seconds']=e['frames']/e['fps']
            rows.append(row)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    tmp=HERE/'per_sequence.csv.tmp'
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    tmp.replace(HERE/'per_sequence.csv')
    for dataset in ['kitti','vbr','7scenes']:
        groups[dataset]={}
        expected=sum(m['dataset']==dataset for m in records)
        for model in MODELS:
            rs=[r for r in rows if r['dataset']==dataset and r['model']==model]
            valid=[r for r in rs if 'ate_m' in r];sp=[r for r in rs if 'fps' in r]
            v={'expected_sequences':expected,'quality_complete':len(valid),'efficiency_complete':len(sp)}
            if len(valid)==expected:
                keys=[k for k in valid[0] if k.endswith(('_m','_deg','_percent'))]
                v['quality_macro']={k:float(np.mean([r[k] for r in valid])) for k in keys}
            if len(sp)==expected:
                v['efficiency_macro']={k:float(np.mean([r[k] for r in sp])) for k in ['fps','peak_allocated_gib','peak_reserved_gib']}
                v['pooled_fps']=sum(r['efficiency_frames'] for r in sp)/sum(r['efficiency_seconds'] for r in sp)
            groups[dataset][model]=v
    summary=dict(status='complete' if completed==2*len(records) and eff_done==2*len(records) else 'partial',
                 quality_completed=completed,efficiency_completed=eff_done,expected=2*len(records),datasets=groups,failures=failures)
    dump(HERE/'summary.json',summary)


def main():
    with (HERE/'.run.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        records=json.loads((HERE/'manifest.json').read_text())
        existing=HERE/'protocol.json'
        if existing.exists() and json.loads(existing.read_text())!=PROTO:
            raise ValueError('Protocol differs from existing run; use a separate result directory')
        dump(existing,PROTO)
        dump(HERE/'status.json',dict(status='running',stage='rescoring_reused_abot_trajectories',updated=time.time()))
        failures=[]
        # Quickly materialize reused outdoor pose quality before GPU work.
        for m in records:
            if 'abot_reused_poses' not in m: continue
            out=HERE/'results'/m['dataset']/m['scene']/'abot';out.mkdir(parents=True,exist_ok=True)
            if not (out/'inference.json').exists():
                shutil.copy2(m['abot_reused_poses'],out/'poses_raw.npy')
                dump(out/'inference.json',dict(status='complete',model='abot',frames=m['frames'],
                     reused=True,source=m['abot_reused_poses'],frame_list_sha256=m['frame_list_sha256']))
            if not (out/'metrics.json').exists():
                score(HERE/'data'/m['dataset']/m['scene']/'manifest.json',out)
        aggregate(records,failures)
        ordered=sorted(records,key=lambda m:({'7scenes':0,'kitti':1,'vbr':2}[m['dataset']],m['scene']))
        for m in ordered:
            manifest=HERE/'data'/m['dataset']/m['scene']/'manifest.json'
            root=HERE/'results'/m['dataset']/m['scene'];root.mkdir(parents=True,exist_ok=True)
            for model in MODELS:
                out=root/model
                try:
                    dump(HERE/'status.json',dict(status='running',dataset=m['dataset'],scene=m['scene'],model=model,updated=time.time()))
                    print('START',m['dataset'],m['scene'],model,time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
                    reused=model=='abot' and 'abot_reused_poses' in m
                    if reused:
                        checked_worker(model,manifest,root/(model+'_efficiency'),limit=min(512,m['frames']),speed=True)
                    else:
                        checked_worker(model,manifest,out)
                        if not (out/'metrics.json').exists(): score(manifest,out)
                    print('DONE',m['dataset'],m['scene'],model,flush=True)
                except Exception as e:
                    traceback.print_exc()
                    failures.append(dict(dataset=m['dataset'],scene=m['scene'],model=model,error=str(e)))
                    dump(HERE/'failures.json',failures)
                aggregate(records,failures)
            comparison_plot(root,m)
        final=json.loads((HERE/'summary.json').read_text())
        dump(HERE/'status.json',dict(status=final['status'],finished=time.time(),failures=failures))
        print('QUEUE FINISHED',final['status'],flush=True)
        return 0 if final['status']=='complete' else 1


if __name__=='__main__': sys.exit(main())
