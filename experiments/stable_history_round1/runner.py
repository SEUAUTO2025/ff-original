from pathlib import Path
import sys,json,gc,os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'experiments/coherent_write_round1'))
from online import get_inputs,gpu_only,load_model,run_one,cv2,torch,masked
from policy import RULES,visibility
OUT=ROOT/'outputs/write_value_round1/coherence/stability'
def dump(file,value):
    tmp=file.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(file)
class Absolute:
    def __init__(self,s,policy):self.s=s;self.policy=policy;self.frame=None
    def remember(self,p):
        pool=self.s._paged;masked(pool);m=visibility(pool.count,pool.scale,pool.window,self.policy)
        pool.visibility.clear();pool.visibility.update(m)
def main():
    plan=json.loads((OUT/'protocol.json').read_text());assert set(plan['order'])==set(RULES)
    cv2.setNumThreads(2);torch.set_num_threads(2);torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cfg=ROOT/'weight/lingbot-map-v2-base-streaming';m=load_model(cfg/'model_weights.pt',config=cfg/'config.json',compile=True,depth=True,max_frames=1024,device='cuda')
    m.warmup(get_inputs(m,'kitti/07',10)[0]['images'][:10],output_device='cuda');gpu_only()
    for i,seq in enumerate(plan['scenes']):
        data=get_inputs(m,seq,plan['frames']);base=OUT/'runs'/seq.replace('/','-');order=plan['order'][i*4:]+plan['order'][:i*4]
        for rep in range(2):
            dest=base/f'r{rep}';dest.mkdir(parents=True,exist_ok=True);policies=['age4', *order]
            if rep:
                policies=list(reversed(policies));ref=dest/'age4.npz'
                if not ref.exists():os.link(base/'r0'/'age4.npz',ref)
            for policy in policies:
                dump(OUT/'progress.json',dict(seq=seq,rep=rep,policy=policy))
                if rep and policy=='age4' and not (dest/'age4.json').exists() and (dest/'age4.npz').exists():
                    (dest/'age4.npz').unlink()
                factory=None if policy=='age4' else lambda s:Absolute(s,policy)
                run_one(m,seq,data,policy,dest,1,writer_factory=factory)
                gc.collect();torch.cuda.empty_cache()
        del data;gc.collect();torch.cuda.empty_cache()
    gpu_only();(OUT/'GPU_done').touch()
if __name__=='__main__':main()
