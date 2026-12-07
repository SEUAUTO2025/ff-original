from pathlib import Path
import json,time,sys
import cv2,torch
root=Path.cwd()
sys.path.insert(0,str(root/'experiments/surface_budget'))
from ling_exp import load_model
from lingbot_map2.aggregator.stream import Stream
w=root/'weight/lingbot-map-v2-base-streaming'
torch.set_num_threads(2);cv2.setNumThreads(2);torch.manual_seed(42);cv2.setRNGSeed(42)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
print('WARM START',flush=True)
model=load_model(w/'model_weights.pt',config=w/'config.json',compile=True,depth=True,max_frames=1024,device='cuda')
m=json.loads((root/'evaluation/lingbot2_vs_abot_20261130/data/kitti/07/manifest.json').read_text())
model.warmup(m['images'][:10],output_device='cuda')
print('WARM DONE',flush=True)
ready=root/'outputs/key4_effect_round/live/ready'
while not ready.exists():time.sleep(2)
from live_batch import run
run(model)
