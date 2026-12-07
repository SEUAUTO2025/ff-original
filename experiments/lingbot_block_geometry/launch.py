import json
import sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'evaluation/lingbot2_target_speed'))
import fast_region
from lingbot_map2 import load_model
torch.set_num_threads(4)
torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
w=ROOT/'weight/lingbot-map-v2-base-streaming'
print('loading frozen native model',flush=True)
model=load_model(w/'model_weights.pt',config=w/'config.json',compile=True,depth=True)
assert (model.width,model.height)==(512,288)
fast_region.install(model,'native')
warm=json.loads((ROOT/'evaluation/lingbot2_vs_abot_20261130/data/kitti/09/manifest.json').read_text())['images'][560:574]
with torch.inference_mode():
    with model.create_stream(output_device='cuda') as stream:
        for i,p in enumerate(warm):
            stream.online(model.prepare(p).to('cuda'),persistent=i<=8 or i==12)
    del stream
    if "--equal-energy" in sys.argv:
        from equal_energy import run
    elif "--roles38" in sys.argv:
        from role_probe import run
    else:
        from block_probe import run
    run(model)
