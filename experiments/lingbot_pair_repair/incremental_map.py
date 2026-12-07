"""Replay an incremental insertion gate; full-frame predictions emulate the local depth provider."""
import json
import numpy as np
from score import ARCHIVE, OUT, SCENES, calc, open_sequence, read

H, W = 36, 64
yy, xx = np.mgrid[4:288:8, 4:512:8]
uv = np.stack((xx, yy, np.ones_like(xx)),axis=-1)


def world_points(z, k, pose):
    camera = (uv @ np.linalg.inv(k).T) * z[...,None]
    return camera @ pose[:3,:3].T + pose[:3,3]


def missing(points, k, pose):
    camera = (points - pose[:3,3]) @ pose[:3,:3]
    camera = camera[camera[:,2] > 0]
    xy = camera @ k.T
    col, row = np.rint((xy[:,:2]/xy[:,2:]-4)/8).astype(int).T
    valid = (row>=0) & (row<H) & (col>=0) & (col<W)
    holes = np.ones((H,W), bool)
    holes[row[valid],col[valid]] = False
    return holes


def replay(key4, native, mode, random_counts=None):
    support = np.zeros_like(key4['conf'],dtype=bool)
    z = key4['z'].copy()
    saved = np.empty((0,3))
    counts = []
    rng = np.random.default_rng(1204)
    for i, is_key in enumerate(key4['native_key']):
        k, pose = key4['K'][i], key4['pose'][i]
        if is_key:
            support[i] = key4['conf'][i]>0
            points = world_points(z[i],k,pose)[support[i]]
            saved = points if mode=='last_key' else np.concatenate((saved,points))
            counts.append(0)
            continue
        mask = np.zeros((H,W),bool)
        if len(saved) and mode != 'keys':
            if mode == 'random':
                mask.flat[rng.choice(mask.size, random_counts[i], replace=False)] = True
            else:
                mask = missing(saved,k,pose)
            valid = (native['conf'][i] > 0) & np.isfinite(native['z'][i]) & (native['z'][i]>0)
            mask &= valid
            # Express reference depth in current key4 output units using shared supported rays.
            overlap = valid & (key4['conf'][i]>0)
            ratio = np.median(key4['z'][i][overlap]/native['z'][i][overlap]) if overlap.any() else 1.
            z[i][mask] = native['z'][i][mask]*ratio
            support[i] = mask
            if mode=='map':
                saved = np.concatenate((saved,world_points(z[i],k,pose)[mask]))
        counts.append(int(mask.sum()))
    return dict(key4,z=z,conf=support),counts


def main():
    rooms={}
    for scene in SCENES:
        key4 = read(OUT/'live'/scene/'key4.npz')
        native = read(OUT/'live'/scene/'full.npz')
        gt = read(ARCHIVE/'geometry'/(scene+'.npz'))
        seq = open_sequence('7scenes/'+scene.rsplit('_',1)[0])
        room={}; budget=None
        for mode in ('keys','last_key','map','random'):
            candidate,counts=replay(key4,native,mode,budget)
            if mode=='map': budget=counts
            if mode=='random': assert counts==budget
            stats=calc(candidate,native,gt,seq)['entire']
            room[mode]={k:stats[k] for k in ('precision_pct','recall_pct','f1_pct')}
            room[mode]['added']=sum(counts)
        rooms[scene]=room
    macro={m:{k:np.mean([r[m][k] for r in rooms.values()]) for k in room[m]} for m in room}
    base=json.loads((OUT/'keyframes_only_map.json').read_text())
    for sc in SCENES:
        assert abs(rooms[sc]['keys']['f1_pct']-base['rooms'][sc]['key4_keys_only']['f1_pct'])<1e-9
    out=dict(description='After first scheduled key in scored interval, compare most recent key coverage vs all scored keys and accepted updates. Occupancy = at least one predicted world point projects onto a 36x64 grid cell. Add current native predicted depth only for selected cells, scale matched to common supported Key4 pixels, using Key4 poses and intrinsics. Key4 scheduled geometry unchanged. Random arm matches incremental count per frame. Uses full-frame depths for offline depth provider, no measured sparse inference latency. All methods see the same full 80-frame RGB-D reference for scoring; no GT during selection.',rooms=rooms,macro=macro)
    (OUT/'incremental_map.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
