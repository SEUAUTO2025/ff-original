"""Causal output-only correction. Ground truth is used exclusively by the scorer."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'evaluation/lingbot2_vs_abot_20261130'))
from score import pose_score


def delta(full, sparse):
    return full @ np.linalg.inv(sparse)


def extrapolate(first, last, ratio):
    out=last.copy()
    rot_last=Rotation.from_matrix(last[:3,:3])
    rot_step=Rotation.from_matrix(first[:3,:3]).inv()*rot_last
    out[:3,:3]=(rot_last*Rotation.from_rotvec(rot_step.as_rotvec()*ratio)).as_matrix()
    out[:3,3]+=ratio*(last[:3,3]-first[:3,3])
    return out


def align(output, reference, sparse_anchor, new_sparse, kind):
    if kind=='se3':
        output[:]=delta(reference,sparse_anchor)@new_sparse
    elif kind=='translation':
        output[:3,3]=new_sparse[:3,3]+(reference[:3,3]-sparse_anchor[:3,3])
    else:
        raise ValueError(kind)


def reconstruct(poses, ids, strategy, kind='se3', stride=1, shadows=None):
    result=poses.copy()
    if strategy=='mixed':
        return result
    if strategy=='sparse_output':
        result[ids]=shadows
        return result
    # Frame i is predicted using only past keyframes and sparse poses through i.
    full_anchor=poses[0]
    sparse_anchor=poses[0]
    for slot in range(1,len(ids)):
        k=ids[slot]
        end=ids[slot+1] if slot+1<len(ids) else len(poses)
        if end==k+1 or slot<24:
            continue
        dense_velocity=lambda ratio: extrapolate(poses[ids[slot-1]],poses[k],ratio/(k-ids[slot-1]))
        if strategy=='shadow':
            if (slot-24)%stride==0:
                full_anchor=poses[k]
                sparse_anchor=shadows[slot]
        elif strategy=='extrapolate_sparse':
            if len(poses[k-2:k])!=2 or k-2<=ids[slot-1]:
                continue
            full_anchor=poses[k]
            sparse_anchor=extrapolate(poses[k-2],poses[k-1],1.)
        elif strategy=='bracket':
            full_anchor=poses[k]
            sparse_anchor=extrapolate(poses[k-1],poses[k+1],-0.5)
        elif strategy=='first_transient':
            full_anchor=dense_velocity(1.)
            sparse_anchor=poses[k+1]
        for i in range(k+1,end):
            if strategy=='dense_velocity':
                result[i]=dense_velocity(i-k)
            else:
                align(result[i],full_anchor,sparse_anchor,poses[i],kind)
    return result


def analyze(sequence, partial):
    old=ROOT/'outputs/lingbot2_commit_read'/sequence
    out=ROOT/'outputs/lingbot2_shadow_fix'/sequence
    out.mkdir(parents=True,exist_ok=True)
    m=json.loads((ROOT/'evaluation/lingbot2_vs_abot_20261130/data'/sequence/'manifest.json').read_text())
    meta=json.loads((old/'B/inference.json').read_text())
    assert meta['frame_list_sha256']==m['frame_list_sha256']
    ids=np.array(meta['keyframes'])
    poses=np.load(old/'B/poses_raw.npy').astype(np.float64)
    mask=np.zeros(len(poses),bool)
    mask[ids]=True
    changes=mask[:-1]!=mask[1:]
    gt=np.load(m['gt'])
    shadows=None
    configs={'mixed':('mixed',),'dense_velocity_control':('dense_velocity',)}
    for kind in ['se3','translation']:
        configs['sparse_extrapolation_'+kind]=('extrapolate_sparse',kind)
        configs['first_transient_'+kind]=('first_transient',kind)
        configs['bracket_'+kind]=('bracket',kind)
    if not partial:
        sh=np.load(out/'shadow.npz')
        np.testing.assert_array_equal(sh['ids'],ids)
        np.testing.assert_array_equal(sh['dense'],poses[ids])
        shadows=sh['sparse'].astype(np.float64)
        configs['dense_commit_sparse_outputs']=('sparse_output',)
        for stride in [1,4,8,16]:
            for kind in ['translation','se3']:
                configs[f'shadow_{kind}_{stride}']=('shadow',kind,stride)
    metrics={}
    for name,params in configs.items():
        pred=reconstruct(poses,ids,*params,shadows=shadows)
        quality,_,_,ae,tr,rr=pose_score(pred,gt)
        metrics[name]=dict(quality,switch_rpe_m=float(np.mean(tr[changes]**2)**.5))
        np.save(out/f'{name}.npy',pred.astype('float32'))
    dest=out/('early.json' if partial else 'metrics.json')
    dest.write_text(json.dumps(metrics,indent=2)+'\n')
    print(sequence,[(k,round(v['ate_m'],5),round(v['rpe_translation_m'],5),round(v['rpe_rotation_deg'],4)) for k,v in metrics.items()],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--partial',action='store_true')
    ap.add_argument('sequence',nargs='+')
    args=ap.parse_args()
    for sequence in args.sequence:
        analyze(sequence,args.partial)
