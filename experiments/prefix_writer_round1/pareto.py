"""Count direct dominance at measured latency; do not infer online accuracy from blending trajectories."""
from pathlib import Path
import csv,json
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/write_value_round1/prefix'

def evaluate():
    data=list(csv.DictReader((OUT/'metrics.csv').open()));allrows={}
    for r in data: allrows[(r['split'],r['seq'],r['policy'])]=r
    numer=[]
    simple=['age4','clock','fixed0','fixed4','fixed8','fixed12','fixed16','fixed24','exactcamera','burst','burst12','spread','random']
    def speed(s,q,sel):
        keys=[(s,q,sel)]+([('retest',q,sel)] if s=='test' and ('retest',q,sel) in allrows else [])
        return np.mean([float(allrows[k]['fps']) for k in keys])
    for (s,q,g),row in allrows.items():
        if s=='retest' or g not in ('gate','gate_abs','directwarp_all','directwarp','exactpose','exactwarp'):continue
        fg=speed(s,q,g);modes=[];candidate=[]
        for m in simple:
            key=s,q,m
            if key not in allrows:continue
            b=allrows[key];fb=speed(s,q,m)
            if fb<fg*.99:continue
            gqkeys=['ate_m','rpe_m','rpe_deg']
            if row['f1_5cm']:
                dense_b=-float(b['f1_5cm']);dense_g=-float(row['f1_5cm'])
            else:
                dense_b=float(b['depth_teacher_pct']);dense_g=float(row['depth_teacher_pct'])
            candidate.append(m)
            if dense_b<=dense_g and all(float(b[k])<=float(row[k]) for k in gqkeys): modes.append(m)
        numer.append(dict(split=s,seq=q,policy=g,speed=float(fg),simple_baselines_at_least_as_fast=candidate,strict_quality_dominators=modes))
    (OUT/'observed_frontier.json').write_text(json.dumps(dict(protocol='A comparator with measured FPS at least 99% of the candidate wins only if no worse in all four geometric dimensions: ATE, translation and rotation RPE, and indoor F1 or outdoor deviation in depth to native. Rates average available forward/reversed timings for each policy on the same sequence. This is a direct finite grid comparison, not an interpolation or significance test.',rows=numer),indent=2));return numer
if __name__=='__main__':evaluate()
