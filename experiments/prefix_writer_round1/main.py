"""Matched-output prefix writes, causal same-time layer attribution, and frozen real-time replay."""
import csv,gc,json,sys,time
from pathlib import Path
import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from prefix import ROOT,Prefix,masked,cheap_features,GROUPS,FULL,CAMERA_MODES
from run import run_one,get_inputs,load_model,DATA,gpu_only,Regional,Stream,dump
from write import attempt
from lingbot_map2.utils.load_fn import uniform_keyframe_ids

OUT=ROOT/'outputs/write_value_round1/prefix'
DEV=['kitti/09','7scenes/chess','vbr/diag_train0_processed_aligned']
HELD=['kitti/03','7scenes/office','vbr/colosseo_train0_processed_aligned']
MASKS={'all':FULL,'none':0,**GROUPS,**{'no_'+k:FULL^v for k,v in GROUPS.items()}}

def decode(p):
    P=p['poses_c2w'][-1].reshape(4,4).float().cpu().numpy().copy();D=p['depth'][-1].reshape(288,512)[4::8,4::8].float().cpu().numpy().copy()
    return P,D

def errors(p,b):
    rel=np.linalg.solve(b[0],p[0]);D=b[1]
    return [100*float(np.mean(np.abs(p[1]-D)/D)),float(100*np.linalg.norm(rel[:3,3])/np.median(D)),float(np.rad2deg(Rotation.from_matrix(rel[:3,:3]).magnitude()))]

@torch.inference_mode()
def verify(model):
    seq='7scenes/chess';meta=json.loads((DATA/seq/'manifest.json').read_text());frames=[model.prepare(im).to(model.device) for im in meta['images'][:9]]
    s=Regional(model,'matching');model._stream=s;w=Prefix(s,'fixed24')
    try:
        for i,fr in enumerate(frames[:8]):
            s.rid=i;p=Stream.online(s,fr,persistent=True)
        s.anchor_update(fr,p);w.remember(p);pool=s._paged;t=s._count;dst=pool.free[-1];fr=frames[-1];s.rid=8
        model.prepare(fr);p=Stream.online(s,fr,persistent=False)
        ids=[0,35,103,373,575];sp=w.sp_addresses(t)
        def sample():return torch.stack([torch.cat((pa[dst,:,ids].flatten(),pa[sp[0],:,sp[1]].flatten())) for pa in pool.pool])
        before=sample();w.frame=fr;w.publish(p);after=sample();d=float((before.float()-after.float()).abs().max())
        assert d<1e-5,d
        pool.visibility[t]=0
        q1=decode(Stream.online(s,fr,persistent=False))
        for pa in pool.pool:pa[dst].fill_(float('nan'))
        q2=decode(Stream.online(s,fr,persistent=False))
        np.testing.assert_array_equal(q1[0],q2[0]);np.testing.assert_array_equal(q1[1],q2[1]);assert np.isfinite(q2[1]).all()
        dump(OUT/'verification.json',dict(max_sampled_kv_error=d,compared_layers=24,patches_per_layer=5,special_per_layer=5,masked_nan_page_invariance=True))
    finally:s.close()

@torch.inference_mode()
def diagnose(model,seq):
    path=OUT/'diagnostic'/(seq.replace('/','-')+'.json');path.parent.mkdir(exist_ok=True)
    if path.exists():return json.loads(path.read_text())
    meta=json.loads((DATA/seq/'manifest.json').read_text());commits=uniform_keyframe_ids(meta['frames'],prefix=8)
    times=set(next(x for x in commits if x>=q) for q in (55,95,155,215));s=Regional(model,'matching');model._stream=s;rows=[]
    try:
        for idx in range(max(times)+1):
            s.rid=idx;fr=model.prepare(meta['images'][idx]).to(model.device)
            if idx not in commits:
                if idx-s.anchor_id>=4:
                    p=Stream.online(s,fr,persistent=False);s.anchor_update(fr,p)
                else:s.online(fr,persistent=False)
                continue
            if idx in times:
                cand=attempt(s,fr);features=cheap_features(s,cand).tolist() if cand else None
            p=Stream.online(s,fr,persistent=True)
            if p is not None:s.anchor_update(fr,p);masked(s._paged)
            if idx not in times:continue
            t=s._count-1;frames=[model.prepare(meta['images'][idx+h]).to(model.device) for h in (1,4,8)];ref=None;measure={}
            for name,mask in MASKS.items():
                s._paged.visibility[t]=mask
                queries=[decode(Stream.online(s,q,persistent=False)) for q in frames]
                if ref is None:ref=queries
                measure[name]=[errors(q,b) for q,b in zip(queries,ref)]
            del s._paged.visibility[t]
            rows.append(dict(seq=seq,frame=idx,logical=t,features=features,horizons=[1,4,8],errors=measure));print('BAND',seq,idx,'no page',np.mean(measure['none'],0).round(3),flush=True)
            if idx==max(times):break
    finally:s.close()
    dump(path,rows);return rows

@torch.inference_mode()
def diagnose_intervening(model,seq,base_rows):
    """Intervening commits are genuinely visible and unaltered. Only T changes at query time."""
    path=OUT/'natural'/(seq.replace('/','-')+'.json');path.parent.mkdir(exist_ok=True)
    if path.exists():return
    meta=json.loads((DATA/seq/'manifest.json').read_text());commits=set(uniform_keyframe_ids(meta['frames'],prefix=8))
    interest={row['frame']:row for row in base_rows};queries={}
    for t in interest:
        for h in (1,4,8):queries.setdefault(t+h,[]).append((t,h))
    measured={t:{m:[] for m in MASKS} for t in interest};interceding={t:[] for t in interest}
    s=Regional(model,'matching');model._stream=s
    try:
        for i in range(max(queries)+1):
            if i not in commits and i not in queries:continue
            s.rid=i;fr=model.prepare(meta['images'][i]).to(model.device)
            for raw,h in queries.get(i,[]):
                t=interest[raw]['logical'];assert t in dict(s._paged.active)
                ref=None
                for name,mask in MASKS.items():
                    s._paged.visibility[t]=mask
                    p=decode(Stream.online(s,fr,persistent=False))
                    if ref is None:ref=p
                    measured[raw][name].append(errors(p,ref))
                del s._paged.visibility[t];interceding[raw].append(sum(raw<cid<i for cid in commits))
            if i in commits:
                p=Stream.online(s,fr,persistent=True)
                if p is not None:masked(s._paged)
    finally:s.close()
    out=[dict(row,intervening_writes=interceding[row['frame']],errors=measured[row['frame']]) for row in base_rows]
    dump(path,out);print('NATURAL',seq,len(out),flush=True)

def cost(v):
    # units: depth deviation %, position deviation % of scene depth, orientation in 1/4 degrees.
    return float(np.mean(np.asarray(v)@np.array([1.,1.,4.])))

def fit_rule(rows,absolute=False):
    good=[r for r in rows if r['features'] is not None]
    assert len(good)>=3
    X=np.array([r['features'] for r in good]);m=X.mean(0);sd=X.std(0).clip(.04,None);A=np.clip((X-m)/sd,-4,4)
    y=np.array([np.log((cost(r['errors']['none'])+.01)/(cost(r['errors']['no_deep'])+.01)) for r in good])
    if absolute:y=np.array([np.arcsinh(cost(r['errors']['none'])-cost(r['errors']['no_deep'])) for r in good])
    Y=y-y.mean()
    w=np.linalg.solve(A.T@A+len(A)*np.eye(A.shape[1])*.5,A.T@Y);th=float(np.median(A@w))
    return dict(mean=m.tolist(),std=sd.tolist(),coef=w.tolist(),threshold=th,n_events=len(good))

def episode(model,seq,n,split,modes,period,gate):
    dest=OUT/split/seq.replace('/','-');dest.mkdir(parents=True,exist_ok=True);src=get_inputs(model,seq,n)
    if split=='retest':
        age=dest/'age4.npz'
        if not age.exists():age.symlink_to(OUT/'test'/seq.replace('/','-')/'age4.npz')
    for mode in modes:
        if mode=='age4' and (dest/'age4.npz').is_symlink():(dest/'age4.npz').unlink()
        gc.collect();dump(OUT/'progress.json',dict(phase=split,seq=seq,mode=mode));kw={};holder=[]
        if mode.startswith(('fixed','only')) or mode in CAMERA_MODES or mode in ('nativespecial','burst','burst12','spread','random','gate','inverse','gate_abs'):
            def factory(s):
                w=Prefix(s,'gate' if mode=='gate_abs' else mode,gate['absolute'] if mode=='gate_abs' else gate);holder.append(w);return w
            kw={'writer_factory':factory}
        import run
        old_attempt=run.attempt
        if mode in ('directwarp','directwarp_all'):run.attempt=lambda s,fr:{}
        try:run_one(model,seq,src,mode,dest,10**6 if mode=='directwarp_all' else period,**kw)
        finally:run.attempt=old_attempt
        if holder:
            events=holder[0].events;dump(dest/(mode+'.events.json'),events)
            f=dest/(mode+'.json');r=json.loads(f.read_text());r['executed_partial_layer_pairs']=sum(e[2] for e in events);r['extra_encoder_calls']=sum(e[2]>0 for e in events)
            if holder[0].coverage:
                r['native_warp_coverage']=holder[0].coverage;r['native_dense_fallback_at']=holder[0].dpt
            if mode=='nativespecial':
                r['real_neural_forwards']+=len(events);r['neural_history_writes']+=len(events)
            if mode in CAMERA_MODES and split!='retest':
                with np.load(dest/(mode+'.npz')) as za, np.load(dest/'age4.npz') as zb:
                    ids=np.array(sorted(i for i in src[2] if i<n))
                    if mode!='exactcamera':
                        delta=float(np.abs(za['poses'][ids]-zb['poses'][ids]).max());r['native_commit_pose_max_abs_error']=delta
                        assert delta<1.e-4,(mode,seq,delta)
                    elif (dest/'native_matched.npz').exists():
                        with np.load(dest/'native_matched.npz') as zo:
                            delta=float(np.abs(za['poses']-zo['poses']).max());dd=float(np.abs(za['depth']-zo['depth']).max());r['same_output_true_state_pose_diff']=delta;r['same_output_true_state_depth_diff']=dd
                            assert max(delta,dd)<1.e-4,(mode,seq,delta,dd)
            dump(f,r)
        holder.clear()

def clear():gc.collect();torch.cuda.empty_cache();gpu_only()

def main():
    cv2.setNumThreads(2);torch.set_num_threads(2);torch.manual_seed(42);cv2.setRNGSeed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    w=ROOT/'weight/lingbot-map-v2-base-streaming';model=load_model(w/'model_weights.pt',config=w/'config.json',compile=True,depth=True,max_frames=1024,device='cuda')
    warm=json.loads((DATA/'kitti/07/manifest.json').read_text())['images'][:10];model.warmup(warm,output_device='cuda');gpu_only();verify(model);clear();print('VERIFIED',flush=True)
    dev=[]
    for seq in DEV:
        rows=diagnose(model,seq);dev+=rows;clear();diagnose_intervening(model,seq,rows);clear()
    gate=fit_rule(dev);gate['absolute']=fit_rule(dev,absolute=True);dump(OUT/'frozen.json',gate)
    for seq in HELD:
        rows=diagnose(model,seq);clear();diagnose_intervening(model,seq,rows);clear()
    for seq in HELD:
        n=320 if seq.startswith('vbr') else 192
        episode(model,seq,n,'test', ['age4','native_matched','skip','clock','fixed0','fixed4','fixed8','fixed12','fixed16','fixed24','exactcamera','exactpose','exactwarp','directwarp','directwarp_all','onlysp8','onlypatch8','onlysp24','nativespecial','burst','burst12','spread','random','gate','gate_abs','inverse'],2,gate);clear()
    for seq,n in [('kitti/05',160),('7scenes/heads',160),('vbr/campus_train0_processed_aligned',320)]:
        episode(model,seq,n,'third',['age4','fixed0','fixed8','fixed16','fixed24','exactcamera','exactpose','exactwarp','directwarp','directwarp_all','spread','burst','gate','gate_abs','inverse'],4,gate);clear()
    for seq in HELD:
        episode(model,seq,320 if seq.startswith('vbr') else 192,'retest',['gate','burst','fixed8','directwarp_all','directwarp','exactwarp','exactpose','exactcamera','fixed0','age4'],2,gate);clear()
    clear();dump(OUT/'gpu_complete.json',dict(status='complete',exclusive=True));(OUT/'GPU_done').touch();print('PREFIX_GPU_DONE',flush=True)
if __name__=='__main__':main()
