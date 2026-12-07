"""Read-only analysis of saved synchronous timings by the native Uniform keyframe schedule."""
from pathlib import Path
import csv
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/lingbot2_research'
def analyze():
    rows=[]
    for meta in sorted(OUT.glob('r*/*/*/*/inference.json')):
        info=json.loads(meta.read_text());times=1000*np.load(meta.parent/'forward_seconds.npy')
        k=np.zeros(len(times),dtype=bool)
        k[info['native']['persistent_raw_ids']]=True
        # Exclude the common initialization period from role-specific latency percentiles.
        warm=np.arange(len(times))>=64
        for group,mask in [('commit',k),('transient',~k),('all',np.ones(len(k),bool))]:
            a=times[mask & warm]
            if len(a):
                rows.append([*meta.parent.relative_to(OUT).parts,group,len(a),a.mean(),*np.percentile(a,[50,95,99])])
    tmp=OUT/'role_latency.tmp'
    with tmp.open('w') as f:
        w=csv.writer(f);w.writerow(['run','policy','dataset','scene','role','frames','mean_ms','p50_ms','p95_ms','p99_ms']);w.writerows(rows)
    tmp.replace(OUT/'role_latency.csv')
if __name__=='__main__':analyze()
