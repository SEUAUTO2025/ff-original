"""Check archived fixed Key4 output against independent native+pair table replay."""
import argparse,csv,json,os
from pathlib import Path

import numpy as np
from metrics import audit_fixed_route

ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser()
p.add_argument('--out', type=Path, default=ROOT/'outputs/key4_refresh_value')
p.add_argument('--archive', type=Path, default=ROOT/'outputs/lingbot_key4_uniform320/results')
a=p.parse_args(); rows=[]
for f in sorted((a.out/'pairs').glob('*.npz')):
    if '.partial.' in f.name:continue
    with np.load(f) as d:ds,scene=str(d['dataset']),str(d['scene'])
    stats=audit_fixed_route(f,a.archive/ds/scene)
    stats['threshold']=1e-4
    stats['pass_1e4']=bool(stats['abs_pose_diff_max']<=1e-4 and not any(stats[k] for k in ['track_mismatches','fallback_mismatches','anchor_mismatches']))
    rows.append(dict(table=f.name,**stats))
if rows:
    tmp=(a.out/f'audit.csv.{os.getpid()}.tmp')
    with tmp.open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    tmp.replace(a.out/'audit.csv')
    for r in rows: print(json.dumps(r))
