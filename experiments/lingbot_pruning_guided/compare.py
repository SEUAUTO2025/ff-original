"""At a fixed native input size, compare the old pruning layouts as read-only frame shortcuts."""
import csv
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEGACY = ROOT/'evaluation/lingbot2_target_speed'
sys.path.insert(0, str(LEGACY))
import bench
import differential
import fast_region
import torch
from lingbot_map2 import load_model

OUT = ROOT/'outputs/lingbot_pruning_guided'
CPU = '/root/miniconda3/envs/abot-lite/bin/python'
CASES = {
    'dev': [('kitti/09',640),('7scenes/office',256),('vbr/diag_train0_processed_aligned',256)],
    'confirm': [('kitti/00',1670),('kitti/07',700),('7scenes/chess_seq-03',400),
                ('7scenes/redkitchen_seq-03',384),('vbr/colosseo_train0_processed_aligned',1024)]
}
N = {'dev':128,'confirm':256}
OLD = json.loads((ROOT/'outputs/lingbot2_pruning_kitti/layouts/12.json').read_text())
CUTS = {'native':[], 'current':OLD[0]['cuts'], **{f'old{i}':v['cuts'] for i,v in enumerate(OLD) if i},
        'local12':[[6,10],[14,14]], 'control12':[[5,9],[14,14]], 'split12':[[5,9],[10,10]],
        'split33':[[5,7],[8,10]], 'core6':[[6,6],[8,9]], 'core8':[[6,6],[8,10]]}
ORDER = ['native','current','local12','split12','control12','old1','split33','old2','core8','core6','old3','old4','old5','old6','old7']

def stamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def save(name, data):
    p=OUT/name
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)

def score():
    with (OUT/'logs/scoring.log').open('a') as log:
        subprocess.run([CPU,str(HERE/'report.py')],env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},
                       cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)

def selection():
    path=OUT/'selection.json'
    if path.is_file():
        return json.loads(path.read_text())['confirm']
    rows=list(csv.DictReader((OUT/'metrics.csv').open()))
    cases=dict(CASES['dev'])
    table={p:{r['scene']:r for r in rows if r['group']=='dev' and r['policy']==p} for p in ORDER}
    if any(set(v)!=set(cases) for v in table.values()):
        raise ValueError('Development scoring incomplete')
    def ratio(p, key):
        return math.exp(sum(math.log(float(table[p][s][key])/float(table['current'][s][key])) for s in cases)/len(cases))
    def rank(p):
        return (ratio(p,'ate_m'),ratio(p,'rpe_rotation_deg'),p)
    alternatives=['local12','control12']+[f'old{i}' for i in range(1,len(OLD))]
    place=min(alternatives,key=rank)
    short=min(('core6','core8'),key=rank)
    peers={1:'split33',2:'split33'}
    control=peers.get(int(place[3:])) if place.startswith('old') else 'split12'
    anchors=['native','current',place,short]+([control] if control else [])
    save('selection.json',dict(frozen=stamp(),direction='lowest geometric mean per-sequence ATE ratio vs current on dev; rotation tie-break',alternate=place,shorter=short,confirm=anchors,ranked=sorted([dict(policy=p,ate_ratio=rank(p)[0],rotation_ratio=rank(p)[1]) for p in alternatives],key=lambda v:v['ate_ratio'])))
    return anchors

def run(extra_controls=False):
    bench.OUT=OUT/'runs'
    for directory in (LEGACY,HERE):
        for p in directory.glob('*.py'):
            bench.LOADED_SOURCES[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    if not extra_controls:
        save('protocol.json',dict(resolution=[512,288],groups=CASES,frames=N,zero_based_group_cuts=CUTS,
         order=ORDER,rank=64,full_keyframes=True,calibration='identical original external 122-clip split, disjoint from KITTI/VBR/7Scenes',comparison='8 old 12-block layouts and local-CKA alternatives; equal block count, number of calibrated segments varies. split12/split33 keep identical physical blocks to current as controls. Separate 6/8-block references. Confirm different placements selected by geometric mean ATE ratio only on dev, shorter placement chosen separately.'))
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    w=ROOT/'weight/lingbot-map-v2-base-streaming'
    model=load_model(w/'model_weights.pt',config=w/'config.json',compile=True,depth=True)
    assert (model.width,model.height)==(512,288)
    warm=json.loads((bench.EVAL/'data/kitti/09/manifest.json').read_text())['images'][560:574]
    with torch.inference_mode():
        groups=['confirm'] if extra_controls else list(CASES)
        for group in groups:
            policies=ORDER if group=='dev' else selection()
            if extra_controls:
                policies=[p for p in ('core6','core8','split12','split33') if p not in policies]
                save('extra_controls.json',dict(policies=policies,decision='Complete both reduced budgets and both same-position split controls on exactly the five confirmation clips, without using confirmation scores for selection.'))
            bench.LENGTH=N[group]
            for name in policies:
                if all((bench.OUT/group/name/scene/'meta.json').exists() for scene,_ in CASES[group]):
                    score()
                    continue
                save('controls_status.json' if extra_controls else 'status.json',dict(phase='running',group=group,policy=name,updated=stamp()))
                if name=='native':
                    fast_region.install(model,'native')
                elif name=='current':
                    differential.install(model,'temporal_first_512')
                else:
                    import placement
                    placement.install(model,name+'_512')
                with model.create_stream(output_device='cuda') as stream:
                    for i,p in enumerate(warm):
                        stream.online(model.prepare(p).to('cuda'),persistent=i<=8 or i==12)
                del stream
                gc.collect()
                for scene,start in CASES[group]:
                    manifest_root=OUT/'inputs' if '_seq-' in scene else bench.EVAL
                    manifest=json.loads((manifest_root/'data'/scene/'manifest.json').read_text())
                    assert start>=bench.WARM and start+bench.LENGTH<=len(manifest['images'])
                    print(stamp(),group,name,scene,flush=True)
                    bench.run(model,name,scene,start,group,manifest_root)
                score()
    save('controls_status.json' if extra_controls else 'status.json',dict(phase='finished',updated=stamp()))

if __name__=='__main__':
    with open('/tmp/lingbot_research_gpu.lock','a') as gpu:
        fcntl.flock(gpu,fcntl.LOCK_EX)
        extra_controls='--complete-controls' in sys.argv[1:]
        try:
            if extra_controls and not (OUT/'selection.json').exists():
                raise RuntimeError('Development selection is not available')
            run(extra_controls)
        except Exception as error:
            prev=OUT/('controls_status.json' if extra_controls else 'status.json')
            info=json.loads(prev.read_text()) if prev.is_file() else {}
            save(prev.name,dict(**{k:v for k,v in info.items() if k not in ('phase','updated')},phase='failed',updated=stamp(),error=repr(error)))
            raise
