"""Score every method on exactly the same native future readouts, including first downstream readers."""
from pathlib import Path
import csv
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/write_value_round1/deep_write'
NATIVE = ('write', 'refresh', 'fallback', 'failed_cheap_native')

def evaluate(folder):
    base = OUT/'holdout'/folder.name if folder.parent.name=='repeat' else folder
    with np.load(base/'native_matched.npz') as teacher:
        P, D, ref = (teacher[k] for k in ('poses','depth','actions'))
    mask = np.isin(ref, NATIVE) & (np.arange(len(ref)) >= 32)
    for path in sorted(base.glob('*.npz')):
        with np.load(path) as data:
            mask &= np.isin(data['actions'], NATIVE)
    # The first actual shared full reader before the next cheap persistent write.
    common = np.flatnonzero(mask)
    writes = np.flatnonzero((ref == 'cheap') & (np.arange(len(ref)) >= 32))
    first = []
    for i,t in enumerate(writes):
        j = np.searchsorted(common, t+1)
        if j < len(common) and (i + 1 == len(writes) or common[j] < writes[i+1]):
            first.append(common[j])
    rows = []
    for path in sorted(folder.glob('*.npz')):
        with np.load(path) as data:
            p,d,action = (data[k] for k in ('poses','depth','actions'))
        for name, ids in [('all',common),('first_after_eligible_write',np.array(first,dtype=int))]:
            assert np.all(np.isin(action[ids],NATIVE))
            if not len(ids):
                continue
            rel = np.linalg.solve(P[ids],p[ids])
            T = np.linalg.norm(rel[:,:3,3],axis=1)/np.median(D[ids],axis=(1,2))*100
            R = np.rad2deg(Rotation.from_matrix(rel[:,:3,:3]).magnitude())
            Z = np.mean(np.abs(d[ids]/D[ids]-1),axis=(1,2))*100
            rows.append(dict(split=folder.parent.name,seq=folder.name,policy=path.stem,panel=name,
                             n=len(ids),depth_pct=Z.mean(),translation_pct=T.mean(),rotation_deg=R.mean(),
                             composite=(Z+T+4*R).mean()))
    return rows

def main():
    rows=[]
    for label in ('development','holdout','repeat'):
        for folder in sorted((OUT/label).glob('*')):
            rows.extend(evaluate(folder))
    with (OUT/'common_read_panel.csv').open('w') as out:
        writer=csv.DictWriter(out,rows[0]);writer.writeheader();writer.writerows(rows)

if __name__=='__main__':
    main()
