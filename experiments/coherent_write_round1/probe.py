"""Is equal-budget mid/deep context from the same time preferable to crossing the two time stamps?"""
import gc,json,sys,time
from pathlib import Path
import numpy as np,cv2,torch
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/write_value_round1/coherence'
sys.path.insert(0,str(ROOT/'experiments/prefix_writer_round1'))
from prefix import GROUPS,FULL,masked
from run import get_inputs,load_model,DATA,gpu_only,Regional,Stream,dump
from lingbot_map2.utils.load_fn import uniform_keyframe_ids
from main import decode
L,M,D=(GROUPS[k] for k in ('shallow','middle','deep'))
# Group masks for the two genuinely computed chronological writes. Exact five special tokens,
# camera states, all other writes, and every incoming query remain common to all conditions.
masks={'ref':(FULL,FULL),'neither':(L,L),'coherent_A':(FULL,L),'coherent_B':(L,FULL),
       'split_AB':(L|M,L|D),'split_BA':(L|D,L|M),'single0':(FULL,0),
       'singleM':(FULL,M),'singleD':(FULL,D),'singleMD':(FULL,M|D)}
def metric_arrays(pred,ref):
    P,Z=pred;Q,T=ref;R=np.linalg.solve(Q,P)
    return dict(depth=np.log(np.maximum(Z,1.e-6)/np.maximum(T,1.e-6)).reshape(-1).astype(float),
                translation=R[:3,3].astype(float)/np.median(T),
                rotation=Rotation.from_matrix(R[:3,:3]).as_rotvec())
def rms(a):return float(np.sqrt(np.mean(a**2)))
def summary(pred):
    arr={k:metric_arrays(v,pred['ref']) for k,v in pred.items()};res={}
    for ch in arr['ref']:
        val={k:d[ch] for k,d in arr.items()}
        sh=[rms(val[k]) for k in ('coherent_A','coherent_B')];sp=[rms(val[k]) for k in ('split_AB','split_BA')]
        # A signed vector-valued difference-in-differences distinguishes true output interaction
        # from a large apparent gain caused by taking norms of additive changes.
        joint=val['singleMD']-val['single0'];m=val['singleM']-val['single0'];d=val['singleD']-val['single0']
        interaction=joint-m-d
        res[ch]=dict(coherent=np.mean(sh).item(),split=np.mean(sp).item(),native_to_neither=rms(val['neither']),
                     single0=rms(val['single0']),joint_change=rms(joint),middle_change=rms(m),deep_change=rms(d),interaction_norm=rms(interaction),
                     raw={k:rms(v) for k,v in val.items()})
    return res
@torch.inference_mode()
def survey(model,seq,rawtargets):
    file=OUT/(seq.replace('/','-')+'.json')
    if file.exists():return
    mf=json.loads((DATA/seq/'manifest.json').read_text());commits=uniform_keyframe_ids(mf['frames'],prefix=8);times={}
    for goal in rawtargets:
        n=next(j for j,c in enumerate(commits) if c>=goal)
        for h in (1,4):
            times.setdefault(commits[n]+h,[]).append((commits[n-1],commits[n],h))
    ids=set(commits);stored={};rows=[];s=Regional(model,'matching');model._stream=s
    try:
        for i in range(max(times)+1):
            if i not in ids and i not in times:continue
            fr=model.prepare(mf['images'][i]).to(model.device);s.rid=i
            for prev,cur,h in times.get(i,[]):
                a,b=stored[prev],stored[cur];pred={};pool=s._paged
                assert a in dict(pool.active) and b in dict(pool.active)
                for label,(first,second) in masks.items():
                    pool.visibility[a]=first;pool.visibility[b]=second
                    pred[label]=decode(Stream.online(s,fr,persistent=False))
                del pool.visibility[a],pool.visibility[b]
                # Check that the original full visibility returns the same output after all interventions.
                par=decode(Stream.online(s,fr,persistent=False))
                for x,y in zip(pred['ref'],par):np.testing.assert_array_equal(x,y)
                rows.append(dict(seq=seq,first=prev,second=cur,horizon=h,metrics=summary(pred)))
            if i in ids:
                p=Stream.online(s,fr,persistent=True)
                if p is not None:
                    masked(s._paged);stored[i]=s._count-1
    finally:s.close()
    dump(file,rows);print('COHERENCE',seq,'events',len(rows),flush=True)
def main():
    torch.set_num_threads(2);cv2.setNumThreads(2);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cfg=json.loads((OUT/'precommit.json').read_text());w=ROOT/'weight/lingbot-map-v2-base-streaming'
    model=load_model(w/'model_weights.pt',config=w/'config.json',compile=True,depth=True,max_frames=1024,device='cuda')
    model.warmup(get_inputs(model,'kitti/07',10)[0]['images'][:10],output_device='cuda');gpu_only()
    for seq in cfg['sequences']:
        survey(model,seq,cfg['nominal_second_write_raw_ids'])
        gc.collect();torch.cuda.empty_cache()
    gpu_only();(OUT/'GPU_done').touch()
if __name__=='__main__':main()
