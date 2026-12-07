import gc,json,sys
from pathlib import Path
import cv2,torch,numpy as np
from deep import Deep,Prefix,ROOT,OUT
from fit import collect,fit,CAL
from run import run_one,get_inputs,load_model,DATA,dump,gpu_only,Regional,Stream

@torch.inference_mode()
def verify(model):
    images=json.loads((DATA/'7scenes/chess/manifest.json').read_text())['images'][:9];s=Regional(model,'matching');model._stream=s;writer=Deep(s,'carry')
    try:
        for i,image in enumerate(images[:8]):
            s.rid=i;fr=model.prepare(image).to(model.device);writer.frame=fr;p=Stream.online(s,fr,persistent=True)
        writer.remember(p);s.anchor_update(fr,p);s.rid=8;fr=model.prepare(images[-1]).to(model.device);writer.frame=fr
        p=Stream.online(s,fr,persistent=False);e,h=writer.state();pool=s._paged;page=pool.free[-1];sample=lambda:torch.stack([q[page,:,[0,19,193,451,575]].flatten() for q in pool.pool[16:]])
        ref=sample();writer.donor=(e,h);writer.correspond=lambda p:writer.grid;writer.publish(p);test=sample();diff=float((ref-test).abs().max());assert diff<1.e-5,diff
        future=Stream.online(s,fr,persistent=False);before=future['depth'].clone()
        for bank in pool.pool[:16]:bank[page].fill_(float('nan'))
        after=Stream.online(s,fr,persistent=False)['depth'];assert torch.equal(before,after) and torch.isfinite(after).all()
        dump(OUT/'verification.json',dict(true_entrance_tail_max_sampled_kv_error=diff,hidden_shallow_nan_invariance=True,layer_pairs_executed=8))
    finally:writer.close();s.close()

def batch(model,seq,n,label,period,modes):
    source=get_inputs(model,seq,n);dest=OUT/label/seq.replace('/','-');dest.mkdir(parents=True,exist_ok=True)
    if label=='repeat' and not (dest/'age4.npz').exists(): (dest/'age4.npz').symlink_to(OUT/'holdout'/seq.replace('/','-')/'age4.npz')
    for mode in modes:
        if mode=='age4' and (dest/'age4.npz').is_symlink():(dest/'age4.npz').unlink()
        gc.collect();dump(OUT/'progress.json',dict(phase=label,seq=seq,mode=mode));holder=[];kw={}
        if mode in ('nospatial','shallow8','warp','carry','carry_paid','diag','ridge','shuffle','unit','identity','weak','oracle'):
            def make(s):
                if mode in ('nospatial','shallow8'):v=Prefix(s,'fixed0' if mode=='nospatial' else 'onlypatch8')
                else:v=Deep(s,mode)
                holder.append(v);return v
            kw=dict(writer_factory=make)
        run_one(model,seq,source,mode,dest,period,**kw)
        if holder:
            dump(dest/(mode+'.events.json'),holder[0].events)
            if mode=='oracle':
                z=dest/(mode+'.json');r=json.loads(z.read_text());r['real_neural_forwards']+=len(holder[0].events);r['neural_history_writes']+=len(holder[0].events);dump(z,r)
        holder.clear()
    del source;gc.collect();torch.cuda.empty_cache();gpu_only()

def main():
    torch.set_num_threads(2);cv2.setNumThreads(2);torch.manual_seed(42);cv2.setRNGSeed(42);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    weight=ROOT/'weight/lingbot-map-v2-base-streaming';m=load_model(weight/'model_weights.pt',config=weight/'config.json',compile=True,depth=True,max_frames=1024,device='cuda')
    warm=json.loads((DATA/'kitti/07/manifest.json').read_text())['images'][:10];m.warmup(warm,output_device='cuda');gpu_only();verify(m);gc.collect();torch.cuda.empty_cache();print('DEEP_VERIFIED',flush=True)
    for seq in CAL:
        collect(m,seq);gc.collect();torch.cuda.empty_cache();gpu_only()
    fit()
    modes=['age4','native_matched','clock','nospatial','shallow8','warp','carry','carry_paid','unit','diag','ridge','weak','shuffle','identity','oracle']
    for seq,n in [('kitti/10',192),('7scenes/redkitchen',192)]:batch(m,seq,n,'development',2,modes)
    for seq,n in [('kitti/05',224),('7scenes/heads',192),('vbr/campus_train0_processed_aligned',384)]:
        batch(m,seq,n,'holdout',2,modes)
    for seq,n in [('kitti/05',224),('7scenes/heads',192),('vbr/campus_train0_processed_aligned',384)]:
        batch(m,seq,n,'repeat',2,['ridge','shuffle','carry_paid','carry','warp','shallow8','age4'])
    gpu_only();(OUT/'GPU_done').touch();print('DEEP_WRITE_GPU_DONE',flush=True)
if __name__=='__main__':main()
