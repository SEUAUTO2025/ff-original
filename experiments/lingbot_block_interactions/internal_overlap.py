"""Does co-located native computation predict geometric interaction of two identity skips?"""
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/lingbot_block_interactions'
PERM=np.random.default_rng(529811).permutation(576)


def table(name, rows):
    if not rows: return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    dest=OUT/name
    tmp=dest.with_suffix('.tmp')
    with tmp.open('w') as f:
        writer=csv.DictWriter(f,fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(dest)


def zrank(x):
    t=rankdata(x,axis=-1)-.5*(x.shape[-1]+1)
    return t/np.maximum(np.linalg.norm(t,axis=-1,keepdims=True),1e-12)


def response(path, ids, R, z):
    with np.load(path) as f:
        assert np.array_equal(f['ids'],ids)
        relative=R.inv()*Rotation.from_matrix(f['poses'][:,:3,:3])
        result={'rot':relative.as_rotvec(degrees=True)}
        if z is not None:
            dep=f['depth'].reshape(z.shape)
            if (dep<=0).any() or not np.isfinite(dep).all():
                raise ValueError(f'Invalid dense output {path}')
            result['logdepth']=np.log(dep)-np.log(z)
    return result


def magnitudes(x, metric):
    length=np.linalg.norm(x,axis=-1)
    return length if metric=='rot' else length/np.sqrt(x.shape[-1])


def partial_rank(x,y,confounds):
    a,b=rankdata(x),rankdata(y)
    a-=confounds@np.linalg.lstsq(confounds,a,rcond=None)[0]
    b-=confounds@np.linalg.lstsq(confounds,b,rcond=None)[0]
    return np.corrcoef(a,b)[0,1] if min(a.std(),b.std())>1e-7 else np.nan


def main():
    cases=json.loads((OUT/'sampling.json').read_text())['scenes']
    raw=[]; summary=[]
    for scene,case in cases.items():
        pairfolder=OUT/'runs/pair'/scene
        files=sorted(pairfolder.glob('b*-b*.npz'))
        if not files:
            continue
        native=Path(case['native'])
        ids=np.array(case['sample_ids'])
        at=ids-case['start']
        with np.load(OUT/'native_trace'/scene/'energy.npz') as f:
            where=np.searchsorted(f['ids'],ids)
            assert np.array_equal(ids,f['ids'][where])
            assert np.array_equal(f['blocks'],np.arange(1,49))
            e=zrank(f['energy'][where].astype(float))
        R=Rotation.from_matrix(np.load(native/'poses.npy')[at,:3,:3])
        z=None
        if scene.startswith('7scenes/'):
            with np.load(native/'depth_samples.npz') as f:
                assert np.array_equal(f['ids'][at],ids)
                z=f['depth'][at].reshape(len(ids),-1)
        singles={}
        rows=[]
        for path in files:
            a,b=[int(t[1:]) for t in path.stem.split('-')]
            for key in a,b:
                if key not in singles:
                    singles[key]=response(OUT/'runs/single'/scene/f'b{key:02d}.npz',ids,R,z)
            both=response(path,ids,R,z)
            A,B=e[:,a-1],e[:,b-1]
            info=dict(split=case['split'],scene=scene,a=a,b=b,
                overlap=float(np.einsum('ij,ij->i',A,B).mean()),
                shuffled=float(np.einsum('ij,ij->i',A,B[:,PERM]).mean()),
                different_frame=float(np.einsum('ij,ij->i',A,np.roll(B,len(B)//2,axis=0)).mean()))
            for k,val in both.items():
                ra,rb=singles[a][k],singles[b][k]
                denom=magnitudes(ra,k)+magnitudes(rb,k)
                residual=magnitudes(val-ra-rb,k)
                info[k+'_singleton_sum']=float(np.mean(denom))
                info[k+'_nonadditive']=float(np.mean(residual))
                info[k+'_relative_nonadditive']=float(np.mean(residual/np.maximum(denom,.1 if k=='rot' else .005)))
            rows.append(info)
        raw.extend(rows)
        # Candidate graph is defined by the ten lowest-risk singletons. Prefer
        # the frozen file's explicit low-risk pool, excluding structural probes.
        pool_path=OUT/'pair_selection.json'
        if not pool_path.exists():
            continue
        pool=set(json.loads(pool_path.read_text())['pool'])
        subset=[r for r in rows if r['a'] in pool and r['b'] in pool]
        if len(subset)!=len(list(combinations(pool,2))):
            continue
        for metric in both:
            def column(k):return np.array([r[k] for r in subset])
            a,b=column('a'),column('b')
            count=(a%2)+(b%2)
            confounds=np.column_stack((np.ones(len(subset)),rankdata(b-a),count==0,count==2,
                                       rankdata(column(metric+'_singleton_sum'))))
            label=column(metric+'_relative_nonadditive')
            summary.append(dict(split=case['split'],scene=scene,metric=metric,pairs=len(subset),
                **{name:float(partial_rank(column(name),label,confounds))
                   for name in ('overlap','shuffled','different_frame')}))
    table('spatial_pair_audit.csv',raw)
    table('spatial_by_scene.csv',summary)
    print(f'{len(raw)} scene-pairs, {len(summary)} scene/metric evaluations',flush=True)


if __name__=='__main__':
    main()
