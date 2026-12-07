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
out=root/'outputs/key4_effect_v2/live'
while not (out/'ready').exists():time.sleep(1)
import importlib.util
sp=importlib.util.spec_from_file_location("effect_v2_bench_gpu",root/"experiments/key4_effect_v2/bench.py")
module=importlib.util.module_from_spec(sp);sp.loader.exec_module(module)
module.run(model)
print('WAIT_LONG',flush=True)
for _ in range(180):
 if (out/'long_ready').exists():
  from bench_long import go
  go(model);break
 time.sleep(1)
