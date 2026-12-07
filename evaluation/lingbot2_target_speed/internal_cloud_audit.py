"""Factor paired cloud differences into camera/depth effects with frames and units fixed."""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

import internal_report as ir
import region_report as rr
from score import cloud_metrics, sim3, transform


def parts(seq,policy):
    ref,_,_,gt=rr.clip_data(seq)
    ids,indices,truth,_=rr.depth_grid(seq)
    folder=rr.RAW/rr.CLIPS[seq]/policy/seq
    poses=np.load(folder/'poses.npy').astype(np.float64)
    valid=np.isin(ref['raw_ids'],ref['commit_ids'])
    s,r,t=sim3(poses[valid,:3,3],gt[valid,:3,3]); poses[:,:3,3]=transform(poses[:,:3,3],s,r,t)
    poses[:,:3,:3]=r@Rotation.from_matrix(poses[:,:3,:3]).as_matrix()
    with np.load(folder/'depth_samples.npz') as raw:
        np.testing.assert_array_equal(raw['ids'],ids)
        depth=raw['depth'].astype(float)*s
        k=raw['intrinsics'].copy()
    return poses[indices],depth,k


def cloud(seq,p,z,k):
    _,_,truth,_=rr.depth_grid(seq)
    x,y,_,_=rr.sampled_pixels()
    coords=[]
    for i,depth in enumerate(z):
        good=np.isfinite(truth[i])&(truth[i]>0)&np.isfinite(depth)&(depth>0)
        coords.append(rr.backproject(x[good],y[good],depth[good],k[i],p[i]))
    return cloud_metrics(rr.centroids(coords),rr.reference_cloud(seq))['f1_05_percent']


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--base',default='fast_region.uniform_384')
    arg.add_argument('--method',required=True)
    arg.add_argument('--suite',choices=['eight','internaltest'],default='eight')
    args=arg.parse_args()
    scenes=ir.INDOOR
    rr.CLIPS.update({s:'region_new' for s in scenes[-2:]})
    if args.suite=='internaltest':
        scenes=list(rr.read(ir.OFFICIAL/'clips.json'))
        rr.CLIPS.update(dict.fromkeys(scenes,'internal_official'))
        rr.BASE=ir.OFFICIAL
    rows=[]
    for seq in scenes:
        pa,za,ka=parts(seq,args.base)
        pb,zb,kb=parts(seq,args.method)
        scores=[cloud(seq,p,z,k) for p,z,k in [(pa,za,ka),(pa,zb,kb),(pb,za,ka),(pb,zb,kb)]]
        rows.append(scores)
    lines=['# 点云 F1 的位姿与深度交叉诊断','',
           f'基线为 {args.base}，候选为 {args.method}。针对同一输入交换整段相机轨迹或相机坐标系下的深度与内参。两侧沿用各自关键帧位姿估出的尺度，各自轨迹先对齐到共同真值坐标。交换组合仅用作诊断。','']
    rr.table(lines,['片段','基线','替换深度和内参','替换位姿','两者均替换'],[[s,*[f'{v:.2f}' for v in vals]] for s,vals in zip([*scenes,'等权平均'],[*rows,np.mean(rows,axis=0)])])
    ir.save(ir.OUT/f'cloud_audit_{args.method}_{args.suite}.md','\n'.join(lines)+'\n')


if __name__=='__main__':main()
