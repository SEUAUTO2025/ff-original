"""Freeze long clips and materialize immutable CPU ground truth for online correction checks."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'outputs/lingbot2_training_free'
OUT = ROOT / 'outputs/lingbot_prune_correction/stream'
sys.path.insert(0, str(ROOT / 'acc-research/experiments/lingbot2_training_free'))
from metrics import geometry, gtposes


def save(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


PER_FRAME=('images','depths','cameras','timestamps','frame_ids','pose_indices')
STARTS={0:64,3:480,4:64,6:320,10:1670,11:700}


def subset(row, indices):
    rec=dict(row)
    for k in PER_FRAME:
        if k in row:
            rec[k]=[row[k][i] for i in indices]
    rec['frames']=len(indices)
    return rec


def records():
    from lingbot_map2.utils.load_fn import uniform_keyframe_ids
    manifest=json.loads((OLD/'manifest.json').read_text())
    fitted={(r['dataset'],r['scene']) for r in manifest['calibration']}
    corpus=json.loads((ROOT/'outputs/abot_multidata_pruning/data.json').read_text())
    lookup={(r['dataset'],r['scene']):r for r in corpus['long_validation']}
    rows=[]
    for idx,start in STARTS.items():
        if idx < 10:
            old=manifest['long_validation'][idx]
            scene=(old['dataset'],old['scene'])
            assert scene not in fitted
            row=dict(lookup[scene])
        else:
            scene='02' if idx==10 else '07'
            row=json.loads((ROOT/'evaluation/lingbot2_vs_abot_20261130/data/kitti'/scene/'manifest.json').read_text())
        size=len(row['images'])
        if 'poses' in row and 'pose_indices' not in row:
            row['pose_indices']=list(range(size))
        commits={int(i) for i in uniform_keyframe_ids(size,prefix=8)}
        end=min(size,start+192)
        ids=sorted(k for k in commits if k<start-64)+list(range(start-64,end))
        pos=ids.index(start)
        rec=subset(row,ids)
        rec.update(manifest_id=idx, input_ids=ids, source_length=size, score_start=start,
                   score_at=pos, score_frames=end-start, key_positions=[j for j,i in enumerate(ids) if i in commits])
        assert sum(i<start for i in commits)==sum(j<pos for j in rec['key_positions'])
        assert ids[pos:]==list(range(start,end))
        if idx in (3,6,10,11):
            assert sum(i<start for i in commits)>=72
        rows.append(rec)
    return rows


def keys(row):
    return set(row['key_positions'])


def token_mode_rec(rec):
    pos=rec['score_at']; ids=rec['input_ids']; k=keys(rec)
    return dict(raw_ids=ids, submitted_raw_ids=[ids[j] for j in sorted(k)],
                submitted_before_score=sum(j<pos for j in k), scored_submitted=sum(j>=pos for j in k),
                scored_ordinary=rec['score_frames']-sum(j>=pos for j in k), source_length=rec['source_length'],
                score_start=rec['score_start'], scored_frames=rec['score_frames'], dataset=rec['dataset'],
                scene=rec['scene'], index=rec['manifest_id'], replayed_before_score=pos, consecutive_warmup=64,
                images_sha256=hashlib.sha256(chr(10).join(rec['images']).encode()).hexdigest())


def cache_path(row):
    return OUT/'gt'/f"{row['manifest_id']:02}_at{row['score_start']}.npz"


def prepare():
    rows=records()
    save(OUT/'protocol.json',dict(
        cases=[token_mode_rec(r) for r in rows],block_numbers=[13,14,17,18,19,20,21,22],
        arms=['native','shared','typed','context','state_dense','state_sparse'],
        resolution=[512,288],timing='Preloaded GPU inputs, synchronized full online inference, both original output heads, before any metrics or transfer. Score only the contiguous evaluation segment.',
        geometry='One similarity alignment per clip for ATE and adjacent RPE; one median depth scale per clip for AbsRel and camera-frame point NRMSE.',
        calibration='Disjoint dataset+scene from all original calibration clips; external scenes from prior validation, not project-blind. Starts fixed before any GPU runs in this correction analysis.',
        order='Rotate arms by case and reverse timing subset. Exact full-source uniform key schedule; replay every submitted frame since raw zero, skip earlier transient frames only. Fully consecutive warmup of 64 raw frames before score.'))
    for row in rows:
        path = cache_path(row)
        if path.is_file():
            continue
        print('prepare GT', row['dataset'], row['scene'], flush=True)
        if row['dataset']=='kitti':
            pose=np.load(row['gt'])[row['input_ids'][row['score_at']:]]
            assert pose.shape==(row['score_frames'],4,4)
            path.parent.mkdir(exist_ok=True)
            tmp=path.with_suffix('.tmp.npz')
            np.savez(tmp,poses=pose)
            tmp.replace(path)
            continue
        measured=subset(row,range(row['score_at'],row['frames']))
        pts = geometry(measured)
        pose = gtposes(measured)
        n = measured['frames']
        assert len(pts)==len(pose)==n
        counts=np.array([len(x[0]) for x in pts])
        loc=np.cumsum([0,*counts]); path.parent.mkdir(exist_ok=True)
        tmp=path.with_suffix('.tmp.npz')
        np.savez(tmp, poses=pose, boundaries=loc, v=np.concatenate([v for v,u,x in pts]).astype(np.uint16),
                 u=np.concatenate([u for v,u,x in pts]).astype(np.uint16),
                 xyz=np.concatenate([x for v,u,x in pts]))
        tmp.replace(path)
    save(OUT/'gt_ready.json', {'frames':sum(row['frames'] for row in rows),'cases':len(rows)})


if __name__ == '__main__':
    prepare()
