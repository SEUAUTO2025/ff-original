"""Resumable training and causal online tests of the camera/special writer."""
import os,sys,json,time
from pathlib import Path
import numpy as np
import torch,cv2
from run import run_one,get_inputs,load_model,DATA,gpu_only,Writer,dump
from learned import OUT,ROOT,LearnedWriter
from learn_train import collect,fit,CAL

def check(model,split,jobs,period,chosen):
    for seq,n in jobs:
        dest=OUT/split/seq.replace('/','-');dest.mkdir(parents=True,exist_ok=True)
        src=get_inputs(model,seq,n)
        modes=['age4','native_matched','skip','clock','project','motion','landmarks','pose','appearance','selected_landmarks','head_copy','head_learned','project_repeat']
        if split.startswith('third'):
            modes=['age4','clock','project','motion','landmarks',chosen,'selected_landmarks']
        for mode in modes:
            dump(OUT/'progress.json',dict(phase=split,seq=seq,mode=mode,period=period))
            kw={}
            if mode in ('pose','appearance','selected_landmarks'):
                variant=chosen if mode=='selected_landmarks' else mode
                kw=dict(writer_factory=lambda s:LearnedWriter(s,variant),landmark_control=mode=='selected_landmarks')
            if mode in ('head_copy','head_learned'):
                hm='copy' if mode=='head_copy' else 'learned'
                kw=dict(writer_factory=lambda s:LearnedWriter(s,chosen,head_mode=hm))
            if mode=='project_repeat':kw=dict(writer_factory=lambda s:Writer(s,'project'))
            run_one(model,seq,src,mode,dest,period,**kw)
        del src

def main():
    torch.set_num_threads(2);cv2.setNumThreads(2);torch.manual_seed(42);cv2.setRNGSeed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    weights=ROOT/'weight/lingbot-map-v2-base-streaming'
    model=load_model(weights/'model_weights.pt',config=weights/'config.json',compile=True,depth=True,max_frames=1024,device='cuda')
    warm=json.loads((DATA/'kitti/07/manifest.json').read_text())['images'][:10]
    print('START_WARM',flush=True);model.warmup(warm,output_device='cuda');gpu_only()
    for seq in CAL:
        dump(OUT/'progress.json',dict(phase='collection',seq=seq));collect(model,seq)
    fit();frozen=json.loads((OUT/'frozen.json').read_text());chosen=frozen['chosen'];print('SELECTED',chosen,flush=True)
    tests=[('kitti/03',192),('7scenes/office',192),('vbr/colosseo_train0_processed_aligned',320)]
    check(model,'test2',tests,2,chosen)
    if frozen[chosen]['mean']<.99:
        check(model,'third4',[('kitti/05',160),('7scenes/heads',160),('vbr/campus_train0_processed_aligned',320)],4,chosen)
    dump(OUT/'GPU_done.json',dict(status='complete'))
    (OUT/'GPU_done').touch()
    print('LEARNED_WRITER_GPU_DONE',flush=True)
if __name__=='__main__':main()
