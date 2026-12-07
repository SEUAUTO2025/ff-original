"""End-to-end future-response vs token-regression writer, same student and compute."""
from pathlib import Path
import argparse,json,sys,random,time
import numpy as np,cv2,torch
from writer import Predictor,OUT,ROOT
sys.path.insert(0,str(ROOT/'experiments/motion_writer_round1'))
from run import get_inputs,run_one
from calibrate import fit,audit
from ling_exp import load_model
def atomic(path,data):
    t=path.with_suffix('.tmp');t.write_text(json.dumps(data,indent=2,allow_nan=False));t.replace(path)
def main():
    torch.set_num_threads(2);cv2.setNumThreads(2);torch.manual_seed(42);cv2.setRNGSeed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    w=ROOT/'weight/lingbot-map-v2-base-streaming'
    model=load_model(w/'model_weights.pt',config=w/'config.json',compile=True,depth=True,max_frames=1024,device='cuda')
    paths=json.loads((ROOT/'evaluation/lingbot2_vs_abot_20261130/data/kitti/07/manifest.json').read_text())['images']
    print('WARMING',flush=True);model.warmup(paths[:10],output_device='cuda')
    with torch.inference_mode():
        fit(model)
        audit(model)
    study=json.loads((OUT/'plan.json').read_text());policies=study['policies'];todos=study['cases']
    for rep in (0,1):
        for label,names in [('development',todos['development']),('fresh',todos['fresh'])]:
            if label=='development' and rep:continue
            for seq in names:
                # References for geometry are computed once per clip before comparing action policies.
                n=study['length'][label];src=get_inputs(model,seq,n)
                folder=OUT/label/seq.replace('/','-')/f'r{rep}';folder.mkdir(exist_ok=True,parents=True)
                order=list(policies)
                if rep:order=order[::-1]
                if rep:
                    prev=folder.parent/'r0'/'age4.npz';alias=folder/'age4.npz'
                    if not alias.exists():alias.symlink_to(prev)
                for pol in order:
                    factory=None
                    if pol in ('token','response','mixed','mass'):
                        factory=lambda s,k=pol: Predictor(s,k)
                    atomic(OUT/'progress.json',dict(split=label,seq=seq,rep=rep,policy=pol))
                    # run_one writes npz, so replace reference symlink before mirrored baseline export.
                    if rep and pol=='age4' and (folder/'age4.npz').is_symlink():(folder/'age4.npz').unlink()
                    run_one(model,seq,src,pol,folder,2,writer_factory=factory)
                del src
    atomic(OUT/'progress.json',dict(status='complete'));(OUT/'GPU_done').touch()
if __name__=='__main__':main()
