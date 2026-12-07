import sys,json
from pathlib import Path
import time_policy
out=Path('outputs/key4_refresh_value')
s=json.loads((out/'selection.json').read_text());root=Path('evaluation/lingbot2_vs_abot_20261130/data')
orig=time_policy.load_model;models=[]
def load(*args,**kw):
 if not models:models.append(orig(*args,**kw))
 return models[0]
time_policy.load_model=load
for seq in ['kitti/07','7scenes/fire','vbr/spagna_train0_processed_aligned']:
 tag=seq.replace('/','-')+'_319';dest=out/'timing'/(tag+'.json')
 if dest.is_file():continue
 print('Begin live timing',seq,s['name'],flush=True)
 sys.argv=['time_policy','--manifest',str(root/seq/'manifest.json'),'--output',str(dest),'--start','319','--length','80','--age',str(s['age']),'--coverage',str(s['coverage']),'--pairs',str(out/'pairs'/(tag+'.npz')),'--require-exclusive']
 time_policy.main()
 # Already warmed, per-policy disposable 16 frames still run for every clip.
 models[0].warmup=lambda *a,**k:None
