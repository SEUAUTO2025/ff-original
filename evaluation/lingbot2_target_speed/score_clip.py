"""CPU metrics for paired short clips. All error units and sample denominators are explicit."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from depth_audit import BASE, DepthAudit
from score import cloud_metrics, pose_score, registered_depth, voxel


def backproject(x, y, z, intrinsics, pose):
    xy1=np.stack((x, y, np.ones_like(x)),axis=-1)
    points=(xy1 @ np.linalg.inv(intrinsics).T)*z[:,None]
    return points @ pose[:3,:3].T + pose[:3,3]


def centroids(coords):
    coords=np.concatenate(coords,axis=0)
    points,_=voxel(coords,np.zeros((len(coords),3),dtype=np.uint8))
    return points


def sampled_pixels():
    # Model's 640->512 center resize then vertical crop of 48 in resized pixels.
    y,x=np.mgrid[4:288:8,4:512:8]
    u=np.rint((x+.5)/.8-.5).astype(int)
    v=np.rint((y+48+.5)/.8-.5).astype(int)
    return x, y, u, v


def registered_samples_for_image(image, u, v):
    path=Path(image)
    return registered_depth(path.with_name(path.name.replace('.color.png','.depth.png')))[v,u]


def depth_score(payload, raw_ids, paths, gt_poses, aligned_poses, scale, commits, policy):
    x,y,u,v=(array.ravel() for array in sampled_pixels())
    gt_k=np.array([[525.,0.,320.],[0.,525.,240.],[0.,0.,1.]])
    ids=payload['ids'].astype(int)
    offsets=np.arange(len(raw_ids))
    expected_ids=raw_ids[(offsets%4)==((offsets//4)%4)]
    np.testing.assert_array_equal(ids, expected_ids,err_msg='Depth IDs must follow the paired phase-rotated sample')
    depths=payload['depth']
    intrinsics=payload['intrinsics']
    expected=(len(ids),36,64)
    if depths.shape != expected or intrinsics.shape != (len(ids),3,3):
        raise ValueError(f'Invalid sampled array shapes {depths.shape}, {intrinsics.shape}')
    support=payload.get('support')
    support_key='direct_support'
    if support is None and policy.startswith(('tracking.', 'robust.', 'epi.')):
        # Native neural outputs and visible splats have positive confidence; placeholder
        # fills have zero confidence. A neural fallback frame can have full coverage.
        confidence=np.asarray(payload['confidence'])
        support=np.isfinite(confidence)&(confidence>0)
        support_key='non_placeholder'
    if support is not None and support.shape!=expected:
        raise ValueError(f'Invalid support shape {support.shape}')
    audit=DepthAudit()
    roles={name:DepthAudit() for name in ('commit','transient')}
    observed=DepthAudit() if support is not None else None
    observed_roles={name:DepthAudit() for name in roles} if observed is not None else {}
    pred_points=[]
    gt_points=[]
    for j,id_ in enumerate(ids):
        i=int(np.searchsorted(raw_ids,id_))
        d=registered_samples_for_image(paths[id_],u,v)
        z=depths[j].ravel().astype(float)
        audit.add(d,z,scale)
        role='commit' if id_ in commits else 'transient'
        roles[role].add(d,z,scale)
        if observed is not None:
            observed.add(d,z,scale,support=support[j])
            observed_roles[role].add(d,z,scale,support=support[j])
        good=(d>0)&np.isfinite(d)
        valid=good&(z>0)&np.isfinite(z)
        gt_points.append(backproject(u[good],v[good],d[good],gt_k,gt_poses[i]))
        pred_points.append(backproject(x[valid],y[valid],z[valid]*scale,intrinsics[j],aligned_poses[i]))
    stats=audit.result()
    stats['by_role']={role:a.result() for role,a in roles.items()}
    if observed is not None:
        stats[support_key]=observed.result()
        stats[support_key]['by_role']={role:a.result() for role,a in observed_roles.items()}
        rgb_support=np.isfinite(depths)&(depths>0)&support.astype(bool)
        committed=np.isin(ids,list(commits))
        def rgb_coverage(mask):
            return dict(pixels=int(mask.size),supported=int(mask.sum()),
                        coverage=float(mask.mean()) if mask.size else None,
                        min_frame_coverage=float(mask.mean(axis=(1,2)).min()) if mask.size else None)
        stats[support_key]['all_rgb_samples']=rgb_coverage(rgb_support)
        for role,indices in (('commit',committed),('transient',~committed)):
            stats[support_key]['by_role'][role]['all_rgb_samples']=rgb_coverage(rgb_support[indices])
        if support_key=='non_placeholder':
            stats[support_key]['definition']='Positive-confidence depth from neural inference or anchor reprojection; coverage uses GT-valid samples, and all_rgb_samples.coverage uses the entire sampled image grid. Both exclude zero-confidence hole fills.'
    if stats['gt_pixels']==0:
        raise ValueError('No valid registered depth samples in clip')
    if stats['predicted_valid']:
        cloud=cloud_metrics(centroids(pred_points),centroids(gt_points))
    else:
        cloud={'f1_05_percent':0.,'precision_05_percent':0.,'recall_05_percent':0.}
    return dict(**stats,scale_source='same per-clip trajectory Sim3 as ATE',voxel_size_m=4/512,
                sample='36x64, phase-rotated frame in each quartet, native 512x288, RGB-registered GT',
                cloud_trajectory_sim3=cloud)


def score(folder):
    meta=json.loads((folder/'meta.json').read_text())
    manifest=json.loads((BASE/'data'/meta['sequence']/'manifest.json').read_text())
    raw_ids=np.asarray(meta['raw_ids'],dtype=int)
    if raw_ids.ndim!=1 or len(raw_ids)<3 or not np.all(np.diff(raw_ids)==1):
        raise ValueError('Expected consecutive raw image IDs; RPE steps must be adjacent')
    gt=np.load(manifest['gt'])[raw_ids]
    pred=np.load(folder/'poses.npy')
    metrics,aligned,(scale,_,_),_,_,_=pose_score(pred,gt)
    result=dict(sequence=meta['sequence'],policy=meta['policy'],frames=len(raw_ids),pose=metrics,
                alignment_scale=scale,path_length_m=float(np.linalg.norm(np.diff(gt[:,:3,3],axis=0),axis=1).sum()))
    if manifest['dataset']=='7scenes':
        with np.load(folder/'depth_samples.npz') as dense:
            result['depth']=depth_score(dense,raw_ids,manifest['images'],gt,aligned,scale,
                                        set(meta['commit_ids']),meta['policy'])
    path=folder/'quality.json'
    data=json.dumps(result,indent=2,allow_nan=False)+'\n'
    # Duplicate CPU invocations can finish the same clip while the queue is scoring it.
    with NamedTemporaryFile(mode='w',dir=folder,prefix='.quality.',delete=False) as handle:
        tmp=Path(handle.name)
        handle.write(data)
    tmp.replace(path)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir',type=Path)
    print(json.dumps(score(parser.parse_args().output_dir),indent=2,allow_nan=False))
