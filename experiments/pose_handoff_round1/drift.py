"""Secondary metric: align the first quarter, audit held-out last quarter and scale consistency."""
from pathlib import Path
import json,csv,sys
import numpy as np
from replay import ROOT,OUT
from metrics import _alignment
def main():
    rows=[]
    for p in OUT.glob('live/*/r0/age4.json'):
        a=json.loads(p.read_text());mf=json.loads((ROOT/'evaluation/lingbot2_vs_abot_20261130/data'/a['seq']/'manifest.json').read_text());g=np.load(mf['gt'])[:a['frames']]
        with np.load(p.with_suffix('.npz')) as z:base=z['poses']
        v=np.isfinite(g).all((1,2));j=np.arange(len(g));s0=v&(j<len(g)//4);s1=v&(j>=3*len(g)//4)
        ag=_alignment(base[s0],g[s0]);Sroot=_alignment(base[v],g[v])[0]
        for q in sorted(p.parent.glob('*.npz')):
            if not q.with_suffix('.json').exists():continue
            with np.load(q) as z:poses=z['poses'];pos=poses[:,:3,3]
            def err(A):
                s,R,t=A;return np.sqrt(np.mean(np.sum((s*pos[s1]@R.T+t-g[s1,:3,3])**2,axis=1)))
            ind=_alignment(poses[s0],g[s0]);sg=_alignment(poses[v],g[v])[0]
            rows.append(dict(seq=a['seq'],policy=q.stem,frames=len(g),prefix_frames=int(s0.sum()),prefix_path_m=np.linalg.norm(np.diff(g[s0,:3,3],axis=0),axis=1).sum(),native_prefix_final_rmse=err(ag),own_prefix_final_rmse=err(ind),scale_full_over_base=sg/Sroot))
    if rows:
        with (OUT/'drift.csv').open('w') as f:
            w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
