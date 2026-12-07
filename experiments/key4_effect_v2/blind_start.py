"""Resume newly frozen controller online evaluation without sharing the inference GPU."""
from pathlib import Path
import json, sys
import cv2, torch
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'experiments/surface_budget'))
from ling_exp import load_model
from blind_bench import run

cv2.setNumThreads(2)
torch.set_num_threads(2)
torch.manual_seed(42)
cv2.setRNGSeed(42)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
w=root/'weight/lingbot-map-v2-base-streaming'
model=load_model(w/'model_weights.pt',config=w/'config.json',compile=True,depth=True,max_frames=1024,device='cuda')
paths=json.loads((root/'evaluation/lingbot2_vs_abot_20261130/data/kitti/07/manifest.json').read_text())['images']
model.warmup(paths[:10],output_device='cuda')
run(model)

from geometry_followup import run as geometry_pairs
geometry_pairs(model)
from longrun import run_additional
run_additional(model)
geometry_pairs(model)

import runpy
runpy.run_path(str(root/'experiments/key4_effect_v2/report.py'),run_name='__main__')
