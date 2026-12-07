import json,sys,torch,cv2
from live import ROOT,one,dump,get_inputs,load_model
OUT=ROOT/'outputs/write_value_round1/confirm'
def main():
    cv2.setNumThreads(2);torch.set_num_threads(2);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cfg=json.loads((OUT/'plan.json').read_text());w=ROOT/'weight/lingbot-map-v2-base-streaming'
    model=load_model(w/'model_weights.pt',config=w/'config.json',compile=True,depth=True,max_frames=1024,device='cuda')
    model.warmup(get_inputs(model,'kitti/07',10)[0]['images'][:10],output_device='cuda')
    for rep in (0,1):
        for scene in cfg['scenes']:
            src=get_inputs(model,scene,cfg['frames']);dest=OUT/scene.replace('/','-')/f'r{rep}'
            dest.mkdir(exist_ok=True,parents=True)
            for mode in (cfg['first'] if not rep else cfg['repeat'][::-1]):
                dump(OUT/'progress.json',dict(scene=scene,rep=rep,policy=mode));one(model,scene,src,dest,mode,rep)
            del src
    (OUT/'GPU_done').touch();dump(OUT/'progress.json',dict(done=True))
if __name__=='__main__':main()
