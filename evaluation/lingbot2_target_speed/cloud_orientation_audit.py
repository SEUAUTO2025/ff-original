"""Isolate the world rotation used to register reconstructed point clouds."""
from argparse import ArgumentParser
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

import internal_report as ir
import region_report as rr
from score import cloud_metrics, icp, sim3, transform


POLICIES = ('fast_region.uniform_384','bootstrap.response_384','native',
            'differential.temporal_first_448','differential.temporal_first_384',
            'anchor_shortcut.response_first_384','full_anchor_pages.full_384',
            'full_anchor_pages.balanced_384','anchor_shortcut.full_first_384',
            'bootstrap.pooled_384','uniform_budget.w448','temporal_secant.adapt_first_384',
            'temporal_secant.wrong_first_384','temporal_secant.zero_first_384')
SCORES = ('centers_f1','directions_f1','gt_poses_f1','centers_icp_f1')


def aligned(poses,scale,r,t):
    out = poses.copy()
    out[:,:3,3] = transform(poses[:,:3,3],scale,r,t)
    out[:,:3,:3] = r @ Rotation.from_matrix(poses[:,:3,:3]).as_matrix()
    return out


def angle(r1,r2):
    return np.rad2deg(Rotation.from_matrix(r1 @ np.swapaxes(r2,-1,-2)).magnitude())


def score(seq,name,prior,with_icp):
    root = rr.RAW/rr.CLIPS[seq]/name/seq
    meta,_,_,gt = rr.clip_data(seq)
    methodmeta = rr.read(root/'meta.json')
    assert all(meta[k] == methodmeta[k] for k in ('warmup_start','raw_ids','commit_ids'))
    keep = np.isin(meta['raw_ids'],meta['commit_ids'])
    ids,idx,truth,_ = rr.depth_grid(seq)
    pred = np.load(root/'poses.npy').astype(float)
    px, gx = pred[keep,:3,3], gt[keep,:3,3]
    s,rc,tc = sim3(px,gx)
    gr,pr = (Rotation.from_matrix(v[keep,:3,:3]).as_matrix() for v in (gt,pred))
    rd = Rotation.from_matrix(gr @ pr.transpose(0,2,1)).mean().as_matrix()
    td = gx.mean(0) - s * rd @ px.mean(0)
    gt_svd = np.linalg.svd(gx - gx.mean(0),compute_uv=False)
    l = gt_svd**2
    result = dict(scale=s,commits=int(keep.sum()),gauge_rotation_deg=float(angle(rd,rc)),
                  center_fit_orient_p50_deg=float(np.median(angle(rc@pr,gr))),
                  rotation_fit_orient_p50_deg=float(np.median(angle(rd@pr,gr))),
                  gt_center_singular_values_m=gt_svd.tolist(),
                  gt_secondary_over_first=float(gt_svd[1]/gt_svd[0]),
                  gt_third_over_first=float(gt_svd[2]/gt_svd[0]),
                  gt_rotation_information_condition=float((l[0]+l[1])/(l[1]+l[2])),
                  gt_keyframe_center_extent_m=float(np.linalg.norm(np.ptp(gx,axis=0))))
    if prior is not None:
        result.update(prior)
    with np.load(root/'depth_samples.npz') as payload:
        z = s*payload['depth'].astype(float)
        ks = payload['intrinsics']
        np.testing.assert_array_equal(payload['ids'],ids)
    x,y,_,_ = rr.sampled_pixels()
    ref = rr.reference_cloud(seq)
    camera_points=[]
    for j in range(len(idx)):
        good = np.isfinite(truth[j]) & (truth[j]>0) & np.isfinite(z[j]) & (z[j]>0)
        camera_points.append(rr.backproject(x[good],y[good],z[j][good],ks[j],np.eye(4)))
    def cloud(p):
        return rr.centroids([c@p[i,:3,:3].T+p[i,:3,3] for c,i in zip(camera_points,idx)])
    def f1(c):
        return cloud_metrics(c,ref)['f1_05_percent']
    cc = cloud(aligned(pred,s,rc,tc))
    if prior is None:
        result['centers_f1'] = f1(cc)
        old = rr.read(ir.OUT/'metrics.json').get(name+'/'+seq)
        if old is None:
            oldf = rr.depth_metrics(seq,root,pred,meta,gt,True)[1]
        else:
            oldf = old['v'][3]
        np.testing.assert_allclose(result['centers_f1'],oldf,atol=1e-7,rtol=0)
        result['original_score_abs_diff'] = abs(result['centers_f1']-oldf)
        result['directions_f1'] = f1(cloud(aligned(pred,s,rd,td)))
        result['gt_poses_f1'] = f1(cloud(gt))
    if with_icp and 'centers_icp_f1' not in result:
        registered,r,t = icp(cc,ref)
        result.update(centers_icp_f1=f1(registered),icp_rotation_deg=float(angle(r,np.eye(3))),
                      icp_translation_m=float(np.linalg.norm(t)))
    return result


def write(data, groups):
    out = ir.OUT/'cloud_orientation_audit'
    ir.save(out.with_suffix('.json'),json.dumps(data,indent=2,allow_nan=False)+'\n')
    lines = ['# 关键帧朝向与点云 F1@5cm','',
             '每个方法使用其原始预测尺度、深度、内参和同一组 64 个采样时刻。中心拟合用提交帧中心估 Sim(3)，朝向拟合用相同提交帧的 GT 与预测朝向差做 SciPy Rotation.mean，再通过两组中心的均值求平移。GT 位姿一列换用每帧真实相机。ICP 从中心 Sim(3) 的点云出发，使用原评分器的刚性点到点优化（对应距离 < 0.1 m，最多 20 轮，最多 10 万个确定性拟合点），固定深度尺度。原 PPT 还使用点对应估计初始 Sim(3)，本列只借用相同 ICP。', '',
             '条件数取 GT 中心对各旋转轴的线性化信息矩阵的最大与最小特征值比。设中心化轨迹奇异值为 σ₁≥σ₂≥σ₃，条件数为 (σ₁²+σ₂²)/(σ₂²+σ₃²)。接近直线的路径使绕直线旋转的约束变弱。', '']
    for group,scenes,_ in groups:
        lines += [f'## {group}','']
        summary = []
        details = []
        for name in POLICIES:
            rows=[]
            for seq in scenes:
                r=data.get(f'{seq}/{name}')
                if r is None:continue
                rows.append(r)
                details.append([seq.split('/')[-1],name,
                                *[f'{r[k]:.2f}' if k in r else '—' for k in SCORES],
                                f"{r['gauge_rotation_deg']:.2f}",f"{r['gt_secondary_over_first']:.3f}",
                                f"{r['gt_rotation_information_condition']:.1f}"])
            if len(rows)==len(scenes):
                summary.append([name,*[f'{np.mean([r[k] for r in rows]):.2f}' if all(k in r for r in rows) else '—' for k in SCORES]])
        rr.table(lines,['完整套件等权均值','中心拟合 F1','朝向拟合 F1','GT 位姿 F1','中心拟合+ICP F1'],summary)
        rr.table(lines,['片段','方法','中心拟合 F1','朝向拟合 F1','GT 位姿 F1','中心拟合+ICP F1','两种拟合旋转夹角 °','σ₂/σ₁','旋转条件数'],details)
    ir.save(out.with_suffix('.md'),'\n'.join(lines)+'\n')


def scan(with_icp):
    out = ir.OUT/'cloud_orientation_audit.json'
    data = rr.read(out) if out.exists() else {}
    fresh=list(rr.read(ir.OFFICIAL/'clips.json'))
    groups=[('新增官方四段',fresh,ir.OFFICIAL),('原有五段',ir.INDOOR,ir.REFERENCE_ROOT)]
    rr.CLIPS.update(dict.fromkeys(ir.INDOOR[-2:],'region_new'))
    rr.CLIPS.update(dict.fromkeys(fresh,'internal_official'))
    for label,scenes,source in groups:
        rr.BASE=source
        for method in POLICIES:
            for seq in scenes:
                root=rr.RAW/rr.CLIPS[seq]/method/seq
                if not (root/'meta.json').exists():continue
                key=f'{seq}/{method}'
                if key in data and (not with_icp or 'centers_icp_f1' in data[key]):continue
                data[key]=score(seq,method,data.get(key),with_icp)
                print(label,key,{k:round(data[key][k],2) for k in SCORES if k in data[key]},flush=True)
                write(data,groups)
        for cached in (rr.clip_data,rr.depth_grid,rr.reference_cloud):
            cached.cache_clear()


if __name__=='__main__':
    arg=ArgumentParser(description=__doc__)
    arg.add_argument('--icp',action='store_true')
    arg.add_argument('--watch',action='store_true')
    args=arg.parse_args()
    while True:
        scan(args.icp)
        if not args.watch:
            break
        statuses=[ir.OUT/f'{name}.{suite}.status' for name in POLICIES[3:]
                  for suite in ('eight','internaltest')]
        existing=[p.read_text().strip() for p in statuses if p.exists()]
        if existing and all(s in ('complete','failed','cancelled') for s in existing):
            break
        time.sleep(30)
