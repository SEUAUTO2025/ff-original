"""Compare rolling visibility to original outputs only on true neural reads shared by all four arms."""
import csv
import importlib.util
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/write_value_round1/coherence'
spec=importlib.util.spec_from_file_location('age_cloud_module',ROOT/'experiments/motion_writer_round1/score.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
def save(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
def score():
    rows=[];conditions=[]
    for seq in json.loads((OUT/'deployment_plan.json').read_text())['scenes']:
        folder=OUT/'age_online'/seq.replace('/','-')
        if seq.startswith('7scenes/'):module.score_scene(folder)
        cp=folder/'cloud.json';cloud=json.loads(cp.read_text())['scores'] if cp.exists() else {}
        loaded={}
        for file in sorted(folder.glob('*.npz')):
            mode=file.stem;report=json.loads(file.with_suffix('.json').read_text())
            with np.load(file) as z:loaded[mode]=[z[k] for k in ('poses','depth','actions')]
            conditions.append({'scene':seq,'mode':mode,**{k:report[k] for k in ('fps','ate_local_sim3_m','ate_common_m','rpe_translation_m','rpe_rotation_deg','real_neural_forwards')},'f1_5cm':cloud[mode]['f1_05_percent'] if cloud else ''})
        P0,D0,A0=loaded['age4']
        for scope in ('latest','all'):
            ids=np.isin(A0,['write','refresh','fallback']) & (np.arange(len(A0))>=8)
            arms=[f'{scope}_{m}_{ph}' for m in ('aligned','split') for ph in ('a','b')]
            for label in arms:ids &= np.isin(loaded[label][2],['write','refresh','fallback'])
            e={}
            for label in arms:
                P,D,_=loaded[label];T=np.linalg.solve(P0[ids].astype(float),P[ids].astype(float))
                e[label]={'translation':np.mean((T[:,:3,3]/np.median(D0[ids],axis=(1,2))[:,None])**2,axis=1),
                          'rotation':np.mean(Rotation.from_matrix(T[:,:3,:3]).as_rotvec()**2,axis=1),
                          'depth':np.mean(np.log(D[ids].astype(float)/D0[ids])**2,axis=(1,2))}
            for metric in ('depth','translation','rotation'):
                a,b=[np.sqrt(np.mean([e[f'{scope}_{m}_{ph}'][metric] for ph in ('a','b')])) for m in ('aligned','split')]
                rows.append(dict(scene=seq,scope=scope,metric=metric,common_true_reads=int(ids.sum()),aligned_rms=a,split_rms=b,ratio=a/b))
    save(OUT/'age_online/summary.csv',conditions);save(OUT/'age_online/readers.csv',rows)
if __name__=='__main__':score()
