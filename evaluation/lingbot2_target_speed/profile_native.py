"""Diagnostic inclusive GPU timeline, separate from benchmark throughput."""
from collections import defaultdict
from pathlib import Path
import json
import torch
from bench import ROOT,EVAL,OUT
from lingbot_map2 import load_model
folder=ROOT/'weight/lingbot-map-v2-base-streaming'
model=load_model(folder/'model_weights.pt',config=folder/'config.json',compile=True,depth=True)
paths=json.loads((EVAL/'data/kitti/09/manifest.json').read_text())['images'][560:660]
model.warmup(paths[:10],output_device='cuda')
agg=model._native.aggregator
events=defaultdict(list)
hooks=[]
def evt():
    e=torch.cuda.Event(enable_timing=True);e.record();return e
def attach(m,category):
    def enter(_m,_a):events[category].append([evt()])
    def leave(_m,_a,_v):events[category][-1].append(evt())
    hooks.extend([m.register_forward_pre_hook(enter),m.register_forward_hook(leave)])
from lingbot_map2.layers.flashinfer_cache import PagedKVCache
orig=PagedKVCache.run
def read_kv(self,*args):
    a=evt();y=orig(self,*args);events['global_attention'].append([a,evt()]);return y
with torch.inference_mode(),model.create_stream(output_device='cuda') as stream:
    for path in paths[:72]:stream.online(model.prepare(path).to('cuda'),persistent=True)
    torch.cuda.synchronize()
    attach(agg.patch_embed,'encoder');attach(model._native.camera_head,'camera');attach(model._native.depth_head,'depth')
    for b in agg.frame_blocks:attach(b,'frame_blocks')
    PagedKVCache.run=read_kv
    for i,path in enumerate(paths[72:]):
        x=model.prepare(path).to('cuda')
        a=evt();stream.online(x,persistent=i%5==0);events['total'].append([a,evt()])
    torch.cuda.synchronize()
for h in hooks:h.remove()
dur={k:sum(a.elapsed_time(b) for a,b in v)/len(events['total']) for k,v in events.items()}
dur['remaining_global_projection_ffn_cache_and_other']=dur['total']-sum(v for k,v in dur.items() if k!='total')
report=dict(frames=len(events['total']),ms_per_frame=dur,percent={k:v/dur['total']*100 for k,v in dur.items()})
(OUT/'native_profile.json').write_text(json.dumps(report,indent=2))
