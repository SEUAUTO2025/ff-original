"""Measure closed-loop Key4 vs commit-anchored, age/previous-coverage refresh.

Real matching, fallback, depth, and persistent cache; independent replay of
identical causal prefix per repeat. GPU image preprocessing/decode not timed.
"""
import argparse, json, os, subprocess, time
from pathlib import Path
import sys
import cv2
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/surface_budget'))
from ling_exp import Regional, load_model
from lingbot_map2.aggregator.stream import Stream
from lingbot_map2.utils.load_fn import uniform_keyframe_ids
import tracking
from metrics import teacher_scale, summarize_pose, rotation_rpe_deg


def gpu_processes():
    try:
        raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory',
             '--format=csv,noheader,nounits'],text=True,timeout=3)
        return [r for r in raw.splitlines() if r.strip()]
    except (OSError,subprocess.SubprocessError):
        return None


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--start',type=int,required=True)
    p.add_argument('--length',type=int,default=80)
    p.add_argument('--age',type=int,choices=[4,6,8],required=True)
    p.add_argument('--coverage',type=float,default=0.)
    p.add_argument('--guard',action='store_true',help='Require nonzero coverage threshold; threshold>0 enables guard even without flag.')
    p.add_argument('--lead',type=int,choices=[0],default=0,help='No lookahead permitted')
    p.add_argument('--pairs',type=Path,help='Exact pair table for this clip (optional scoring aid; not visible to routing)')
    p.add_argument('--require-exclusive',action='store_true',
       help='Refuse timing when another GPU compute process is seen at repeat boundaries.')
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if a.guard and not a.coverage>0:raise ValueError('--guard requires positive --coverage')
    if not 0<=a.coverage<=1:raise ValueError('--coverage must be in [0,1]')
    m=json.loads(a.manifest.read_text())
    n=m['frames']; stop=a.start+a.length
    if a.start<7 or (a.start-7)%4 or a.length<5 or stop>n:raise ValueError('Start must be real Key4 refresh frame >=7 and length >=5 within sequence')
    ids=np.arange(a.start,stop)
    commits=set(uniform_keyframe_ids(n,prefix=8))
    def regular(i):return i<8 or (i>=11 and (i-11)%4==0)
    gt=np.load(m['gt'])[ids]
    pairs=None
    if a.pairs:
        with np.load(a.pairs) as z:pairs={k:z[k] for k in z.files}
        if not np.array_equal(pairs['ids'],ids) or str(pairs['frame_list_sha256'])!=m['frame_list_sha256']:raise ValueError('Wrong pair table')
        if int(pairs['gap'])<a.age:raise ValueError('Insufficient pair table age')
    w=ROOT/'weight/lingbot-map-v2-base-streaming'
    torch.set_num_threads(2);cv2.setNumThreads(2);torch.manual_seed(42);cv2.setRNGSeed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    model=load_model(w/'model_weights.pt',config=w/'config.json',compile=True,depth=True,max_frames=1024,device='cuda')
    model.warmup(m['images'][:10],output_device='cuda')
    frames={i:model.prepare(m['images'][i]).to(model.device) for i in range(stop) if i>=a.start or i in commits}
    # The official splat already returns a host coverage scalar. Record it without a second kernel/sync.
    original=tracking.splat
    last_cov=None
    def capture(*args,**kw):
        nonlocal last_cov
        v=original(*args,**kw);last_cov=v[2];return v
    tracking.splat=capture
    traces={}; stats=[]
    def run(policy,rep,limit,record):
        nonlocal last_cov
        cv2.setRNGSeed(42);torch.manual_seed(42)
        ss=Regional(model,'matching');model._stream=ss
        try:
            for i in sorted(k for k in commits if k<a.start):
                Stream.online(ss,frames[i],persistent=True)
            prev_coverage=1.
            times=[];poses=[];kinds=[];refs=[];covs=[];agen=[]
            start_proc=gpu_processes() if record else None
            if record and a.require_exclusive and (start_proc is None or any(int(x.split(',')[0])!=os.getpid() for x in start_proc)):
                raise RuntimeError('GPU not exclusive before timing: '+str(start_proc))
            for j,i in enumerate(ids[:limit]):
                frame=frames[int(i)]
                torch.cuda.synchronize(); t=time.perf_counter()
                ss.rid=int(i)
                commit=i in commits
                old=ss.anchor_id; age=int(i-old) if old>=0 else 0
                if policy=='fixed':
                    refresh=regular(i)
                else:
                    refresh=(j==0 or commit or age>=a.age or prev_coverage<a.coverage)
                if j==0 or commit or refresh:
                    pred=Stream.online(ss,frame,persistent=commit)
                    if refresh or j==0:
                        ss.anchor_update(model.prepare(frame),pred);prev_coverage=1.
                    kind='commit_refresh' if commit and refresh else ('commit' if commit else 'scheduled')
                else:
                    last_cov=None
                    pred=ss.online(frame,persistent=False)
                    if ss.tracked:
                        assert last_cov is not None and last_cov>=.80
                        prev_coverage=last_cov;kind='match'
                    else:
                        assert ss.anchor_id==i
                        prev_coverage=1.;kind='fallback'
                torch.cuda.synchronize(); times.append(time.perf_counter()-t)
                poses.append(pred['poses_c2w'][-1].detach().cpu().numpy().copy().reshape(4,4))
                kinds.append(kind);refs.append(old);covs.append(prev_coverage);agen.append(age)
                del pred
            assert ss._count==sum(x<=int(ids[limit-1]) for x in commits)
            end_proc=gpu_processes() if record else None
            if record and a.require_exclusive and (end_proc is None or any(int(x.split(',')[0])!=os.getpid() for x in end_proc)):
                raise RuntimeError('GPU not exclusive after timing: '+str(end_proc))
        finally:ss.close()
        if not record:return
        times=np.array(times); poses=np.stack(poses);kinds=np.array(kinds);ages=np.array(agen)
        sec=times[1:]
        kept=kinds[1:]
        s=dict(policy=policy,rep=rep,fps=float(1/sec.mean()),p50_ms=float(np.median(sec)*1000),
               p95_ms=float(np.quantile(sec,.95)*1000),counted=len(sec),commits=int(np.isin(kept,['commit','commit_refresh']).sum()),
               commit_anchor=int((kept=='commit_refresh').sum()),native=int((kept!='match').sum()),
               extra_native=int(np.isin(kept,['scheduled','fallback']).sum()),fallbacks=int((kept=='fallback').sum()),
               matched=int((kept=='match').sum()),gpu_processes=[start_proc,end_proc])
        if pairs is None:
            valid=np.isfinite(gt).all(axis=(-1,-2));valid=valid[:-1]&valid[1:]
            r=rotation_rpe_deg(poses[:-1][valid],poses[1:][valid],gt[:-1][valid],gt[1:][valid])
            s['rpe_rotation_deg']=float(np.sqrt(np.mean(r**2)))
        else:
            scale=teacher_scale(pairs['native_pose'],gt)
            s.update(summarize_pose(poses,gt,scale,native_poses=pairs['native_pose']))
            match=kinds=='match'; fail=kinds=='fallback'; js=np.arange(len(times))
            same=bool(np.all(pairs['ok'][js[match],ages[match]]) and not np.any(pairs['ok'][js[fail],ages[fail]]))
            ref=pairs['native_pose'].copy()
            ref[match]=pairs['match_pose'][js[match],ages[match]]
            max_abs=float(np.max(np.abs(ref-poses))) if np.isfinite(ref).all() else None
            s['pairs_pose_max_abs']=max_abs
            s['pairs_agree']=bool(same and max_abs is not None and max_abs<=1e-4)
            if s['pairs_agree']:
                d=np.zeros(len(poses),float);d[match]=pairs['depth_rel'][js[match],ages[match]]
                s['depth_vs_native_pct']=float(100*d.mean())
        traces[str(rep)+'_dt']=times;traces[str(rep)+'_poses']=poses
        traces[str(rep)+'_kind']=kinds;traces[str(rep)+'_ref']=np.array(refs)
        traces[str(rep)+'_last_accepted_coverage']=np.array(covs)
        stats.append(s)
        print(policy,rep,'fps',s['fps'],'native',s['native'],'p95',s['p95_ms'],flush=True)
    try:
        for policy in ('fixed','adaptive'):run(policy,-1,min(len(ids),16),False)
        for rep,policy in enumerate(('fixed','adaptive','adaptive','fixed')):run(policy,rep,len(ids),True)
    finally:tracking.splat=original
    a.output.parent.mkdir(parents=True,exist_ok=True)
    summary={}
    for policy in ('fixed','adaptive'):
        group=[s for s in stats if s['policy']==policy];d=np.concatenate([traces[str(s['rep'])+'_dt'][1:] for s in group])
        summary[policy]=dict(fps=float(1./np.mean(d)),p95_ms=float(np.quantile(d,.95)*1000),native_counts=[s['native'] for s in group])
    report=dict(dataset=m['dataset'],scene=m['scene'],start=a.start,length=a.length,age=a.age,coverage_threshold=a.coverage,
                timing='ABBA paired, preprocessed GPU input; one frame at a time including matching/true fallback/depth; shared first anchor excluded from timing and counts, included in quality; actual full-sequence history commits',
                summary=summary,ratio=summary['adaptive']['fps']/summary['fixed']['fps'],runs=stats)
    tmp=a.output.with_suffix('.partial.json')
    np.savez_compressed(a.output.with_suffix('.traces.npz'),ids=ids,**traces)
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False));tmp.replace(a.output)
if __name__=='__main__':main()
