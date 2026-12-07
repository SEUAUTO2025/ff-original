"""Full 96-frame finalist readout with shared native anchors, per-frame dense GT and adjacent RPE."""
import json

import numpy as np

from score_interactions import OUT, PREV, Scene, csv_atomic, geo


def main():
    summaries=[]
    for native in sorted(PREV.glob('*/*/meta.json')):
        folder=native.parent
        name=str(folder.relative_to(PREV))
        candidates=sorted((OUT/'runs/dense'/name).glob('*.npz'))
        candidates=[p for p in candidates if '.tmp.' not in p.name and p.stem!='native']
        if not candidates: continue
        m=json.loads(native.read_text()); ids=np.asarray(m['raw_ids']); key=np.isin(ids,m['commit_ids'])
        ctx=Scene(name,ids[~key]); sim=ctx.sim
        ref=np.load(folder/'poses.npy')
        gt,_,_=geo.measured_truth(m);gt=geo.proper(gt[ids])
        baseline=geo.aligned(ref,sim)
        if hasattr(ctx,'native_z'):
            with np.load(folder/'depth_samples.npz') as f:
                refz=f['depth'][key]; refk=f['intrinsics'][key]
        rms=lambda x: float(np.sqrt(np.mean(np.square(x))))
        for p in [None,*candidates]:
            if p is None:
                blocks=[];pose=baseline; metrics=ctx.native
            else:
                with np.load(p) as z:
                    assert np.array_equal(z['ids'],ids),p
                    blocks=z['blocks'].tolist();pred=z['poses']
                    assert np.array_equal(pred[key],ref[key]),p
                    sampled=OUT/'runs/multi'/name/p.name
                    if sampled.is_file():
                        with np.load(sampled) as ordinary:
                            take=np.searchsorted(ids,ordinary['ids'])
                            assert np.array_equal(ids[take],ordinary['ids'])
                            for field in ('poses','intrinsics','depth'):
                                if field in ordinary:
                                    assert np.array_equal(ordinary[field],z[field][take]),(p,field)
                    pose=geo.aligned(pred,sim)
                    if hasattr(ctx,'native_z'):
                        assert np.array_equal(z['depth'][key],refz) and np.array_equal(z['intrinsics'][key],refk),p
                        metrics=ctx.score(pred[~key],z['depth'][~key],z['intrinsics'][~key])
                    else:
                        metrics=ctx.score(pred[~key])
            rot,tr=geo.rel_error(pose[:-1],pose[1:],gt[:-1],gt[1:])
            r=dict(scene=name,split=m['group'],arm='native' if p is None else p.stem,blocks=json.dumps(blocks),
                n=len(ids),ordinary=int(sum(~key)),keys=int(sum(key)),start=int(ids[0]),
                fixed_anchor_ate_m=rms(np.linalg.norm(pose[:,:3,3]-gt[:,:3,3],axis=1)),
                adjacent_rpe_rot_deg=rms(rot),adjacent_rpe_trans_m=rms(tr))
            for k,v in metrics.items():
                r[k+'_ordinary']=float(np.mean(v))
            summaries.append(r)
    csv_atomic(OUT/'dense_quality.csv',summaries)
    print(f'{len(summaries)} dense clip arms',flush=True)


if __name__=='__main__':main()
