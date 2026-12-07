import json
import time
from pathlib import Path
import torch
import cv2
from lingbot_map2 import load_model
root=Path.cwd()
out=root/'outputs/write_value_round1/quality'
w=root/'weight/lingbot-map-v2-base-streaming'
cv2.setNumThreads(2); torch.set_num_threads(2)
torch.manual_seed(42); cv2.setRNGSeed(42)
model=load_model(w/'model_weights.pt',config=w/'config.json',compile=False,depth=True,max_frames=1024)
print('MODEL_LOADED',flush=True)
while not (out/'protocol.ready').exists():time.sleep(1)
from quality import study
study(model)
