import csv
import json
import os
import statistics as st
import sys
from pathlib import Path
root = Path(__file__).resolve().parents[2]
import importlib.util
spec=importlib.util.spec_from_file_location('coherence_cloud_score',root/'experiments/motion_writer_round1/score.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
score_scene=module.score_scene
out = root/'outputs/write_value_round1/coherence'
summary=[]
for seq in json.loads((out/'deployment_plan.json').read_text())['scenes']:
    base=out/'online'/seq.replace('/','-')
    if seq.startswith('7scenes/'):
        score_scene(base/'r0')
    cloud=base/'r0/cloud.json'
    c=json.loads(cloud.read_text())['scores'] if cloud.exists() else {}
    for scheme, modes in [('age4',['age4']),('aligned',['aligned_a','aligned_b']),('split',['split_a','split_b'])]:
        rr=[json.loads((base / f'r{r}' / (m+'.json')).read_text()) for r in (0,1) for m in modes]
        keys=['fps','ate_local_sim3_m','rpe_translation_m','rpe_rotation_deg','depth_delta_pct']
        vs={k:st.mean(d[k] for d in rr) for k in keys}
        vs['fps']=st.geometric_mean(d['fps'] for d in rr)
        f=st.mean(c[m]['f1_05_percent'] for m in modes) if c else None
        summary.append(dict(sequence=seq,method=scheme,**vs,f1=f))
with (out/'online/summary.csv').open('w') as fh:
    w=csv.DictWriter(fh,summary[0].keys());w.writeheader();w.writerows(summary)
