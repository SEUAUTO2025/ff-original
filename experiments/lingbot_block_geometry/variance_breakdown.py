"""Descriptive two-way decomposition for the balanced frame-by-block interventions."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from conditional_geometry import OUT, write

FIELDS = ('gt_key_rot_delta_deg','gt_key_trans_delta_m','gt_depth_absrel_delta_pp','covis_delta_cm')


def main():
    with (OUT/'conditional_frames.csv').open() as f:
        sources=defaultdict(list)
        for r in csv.DictReader(f):
            sources[r['scene']].append(r)
    decomposed, medians, transfer = [], [], []
    for scene, rows in sorted(sources.items()):
        clips = defaultdict(list)
        for r in rows:
            clips[int(r['block'])].append(r)
        if len(clips) != 6:
            continue
        for blocks in (sorted(clips), [9,10,23,24]):
            arms = [sorted(clips[b],key=lambda r:int(r['raw_id'])) for b in blocks]
            same_ids=[r['raw_id'] for r in arms[0]]
            assert all([r['raw_id'] for r in v]==same_ids for v in arms)
            group=arms[0][0]['group']
            for field in FIELDS:
                if not arms[0][0].get(field):
                    continue
                x=np.array([[float(r[field]) for r in arm] for arm in arms])
                x=x[:,np.isfinite(x).all(axis=0)]
                centered=x-x.mean()
                total=np.square(centered).sum()
                by_block=x.shape[1]*np.square(centered.mean(axis=1)).sum()/total
                by_frame=x.shape[0]*np.square(centered.mean(axis=0)).sum()/total
                decomposed.append(dict(scene=scene,group=group,blocks=','.join(map(str,blocks)),field=field,
                    n_frames=x.shape[1],block_fraction=by_block,frame_fraction=by_frame,
                    interaction_fraction=1.-by_frame-by_block))
                if len(blocks)==6:
                    values=np.median(x,axis=1)
                    ranks=rankdata(values)
                    for b,med,rank in zip(blocks,values,ranks):
                        medians.append(dict(group=group,scene=scene,field=field,block=b,median=med,rank=rank))
    for field in FIELDS:
        sub=[m for m in medians if m['field']==field]
        train=[m for m in sub if m['group']=='dev']
        if not train:
            continue
        blocks=sorted({m['block'] for m in train})
        predicted=[np.mean([m['rank'] for m in train if m['block']==b]) for b in blocks]
        for sc in sorted({m['scene'] for m in sub if m['group']=='confirm'}):
            actual=sorted([m for m in sub if m['scene']==sc],key=lambda m:m['block'])
            assert [m['block'] for m in actual]==blocks
            rho=spearmanr(predicted,[m['median'] for m in actual]).statistic
            transfer.append(dict(scene=sc,field=field,rank_correlation=float(rho)))
    write('block_frame_variation.csv',decomposed)
    write('block_medians.csv',medians)
    write('block_rank_transfer.csv',transfer)


if __name__=='__main__':
    main()
