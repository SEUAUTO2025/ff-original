"""Local tangent-space effects of quadrant and sampled stage interventions."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT/"outputs/lingbot_spatial_recompute"
QUADS = [f"q{i}@.25" for i in range(4)]
SAMPLED = [f"random{i}@.25" for i in range(3)] + ["uniform@.25"]
REQUIRED = ["base", "native", "all_patch", "special", "residual@.25", "reslow@.25", *QUADS, *SAMPLED]


def load_clip(folder):
    meta = json.loads((folder/"base/meta.json").read_text())
    if meta["resolution"] != [512,288]:
        raise ValueError("Only native 512x288 clips are valid")
    ids = np.array(meta["raw_ids"])
    commits = np.isin(ids, meta["commit_ids"])
    poses = {}
    for name in REQUIRED:
        m = json.loads((folder/name/"meta.json").read_text())
        if any(m[k] != meta[k] for k in ("raw_ids", "commit_ids", "schedule", "resolution", "manifest")):
            raise ValueError(f"Unpaired intervention {folder/name}")
        poses[name] = np.load(folder/name/"poses.npy").astype(float)
    gt = np.load(json.loads(Path(meta["manifest"]).read_text())["gt"])[ids]
    return meta, poses, gt, commits


def so3(poses):
    return Rotation.from_matrix(poses[:,:3,:3])


def view_steps(poses):
    return so3(poses)[:-1].inv().apply(np.diff(poses[:,:3,3],axis=0))


def get_effects(poses):
    base = poses["base"]
    rb = so3(base)
    db = rb[:-1].inv()*rb[1:]
    vb = view_steps(base)
    results = {}
    for name,p in poses.items():
        ro = so3(p)
        di = ro[:-1].inv()*ro[1:]
        results[name] = dict(
            R_abs=(rb.inv()*ro).as_rotvec(),
            R_step=(db.inv()*di).as_rotvec(),
            t_abs=rb.inv().apply(p[:,:3,3]-base[:,:3,3]),
            t_step=view_steps(p)-vb,
        )
    return results


def squared(x):
    return np.sum(x*x,axis=-1)


def fit_amplitude(x, target):
    return float(np.sum(x*target)/max(np.sum(x*x),1e-24))


def vector_stats(x, target):
    target_e = np.sum(squared(target))
    den = np.sqrt(squared(x)*squared(target))
    active = den>1e-16
    if not np.any(active) or target_e<=1e-16:
        return dict(n=len(x), nonzero=int(active.sum()))
    dots = np.sum(x*target,axis=-1)
    return dict(n=len(x), nonzero=int(active.sum()),
                global_cos=float(np.sum(dots)/np.sqrt(np.sum(squared(x))*target_e)),
                median_frame_cos=float(np.median(dots[active]/den[active])),
                pct_away=float(100*np.mean(dots[active]<0)),
                recovery=float(1-np.sum(squared(target-x))/target_e),
                projection_fraction=float(np.sum(dots)/target_e),
                best_scalar=fit_amplitude(x,target))


def quadrant_sum(xs, native, patches):
    added=xs.sum(axis=0)
    dot=[]; cos=[]
    for a in range(4):
        for b in range(a):
            va,vb=xs[a],xs[b]
            d=np.sum(va*vb,axis=1)
            norm=(np.linalg.norm(va,axis=1)*np.linalg.norm(vb,axis=1))
            c=d[norm>1e-16]/norm[norm>1e-16]
            cos.extend(c); dot.extend(c<0)
    denom=np.linalg.norm(xs,axis=2).sum(axis=0)
    valid=denom>1e-10
    return dict(sum_vs_native=vector_stats(added,native),
                sum_vs_all_patch=vector_stats(added,patches),
                median_pair_cos=float(np.median(cos)) if cos else None,
                percentage_opposing_quadrant_pairs=float(100*np.mean(dot)) if dot else None,
                sum_norm_over_sum_individual_norms=float(np.linalg.norm(added,axis=1)[valid].sum()/denom[valid].sum()) if valid.any() else None)


def feature_priority(folder, raw_ids, commits, effects):
    # The first gap has identical inputs for all arms; the second also contains effects from gap 1.
    z=np.load(folder/"residual@.25/route.npz")
    np.testing.assert_array_equal(z["raw_ids"],raw_ids[~commits])
    ids=z["patch_ids"].astype(int)
    quadrant=(ids//32>=9).astype(int)*2+(ids%32>=16).astype(int)
    out={}
    for idx,stage in enumerate(z["stage_start"]):
        share=np.stack([(quadrant[:,idx]==q).mean(axis=1) for q in range(4)],axis=1)
        by_kind={}
        for k in ("R_abs","t_abs"):
            t=effects["native"][k][~commits]
            gain=np.stack([squared(t)-squared(t-effects[q][k][~commits]) for q in QUADS],axis=1)
            # Per-frame rank correlation across only the four quadrant options; ties are averaged.
            ss=rankdata(share,axis=1)-2.5; gg=rankdata(gain,axis=1)-2.5
            scale=np.sqrt(squared(ss)*squared(gg)); valid=scale>1e-12
            top=(share==share.max(1,keepdims=True)); best=(gain==gain.max(1,keepdims=True))
            chance_equivalent=(top*best).sum(1)/(top.sum(1)*best.sum(1))
            by_kind[k]=dict(n=len(gain),rankable=int(valid.sum()),
                            mean_spearman=float(np.mean(np.sum(ss[valid]*gg[valid],axis=1)/scale[valid])) if valid.any() else None,
                            top1_fractional_accuracy=float(chance_equivalent.mean()))
        out[str(int(stage))]=by_kind
    return out


def score_poses(p,g):
    # Same Umeyama orientation, one shared per-trajectory length scale; rotations of p are absolute camera-to-world.
    from sys import path
    scorer=str(ROOT/'evaluation/lingbot2_vs_abot_20261130')
    if scorer not in path:
        path.insert(0,scorer)
    from score import pose_score
    return pose_score(p,g)[0]


def scaled_pose(base,arm,alpha_r,alpha_t):
    out=base.copy()
    rb=so3(base)
    dR=(rb.inv()*so3(arm)).as_rotvec()
    out[:,:3,:3]=(rb*Rotation.from_rotvec(alpha_r*dR)).as_matrix()
    out[:,:3,3]+=alpha_t*(arm[:,:3,3]-base[:,:3,3])
    return out


def analyze(folder):
    meta,poses,gt,commits=load_clip(folder)
    e=get_effects(poses)
    result={}
    for k in e["base"]:
        if k.endswith("abs"):
            groups={"read":~commits}
        else:
            p,c=commits[:-1],commits[1:]
            groups={"any_read":~(p&c),"key_to_read":p&~c,"read_to_key":~p&c,"read_to_read":~p&~c}
        for group,idx in groups.items():
            if not idx.any():
                continue
            t=e["native"][k][idx]
            arms={s:vector_stats(e[s][k][idx],t) for s in REQUIRED if s not in ("base","native")}
            xs=np.stack([e[q][k][idx] for q in QUADS])
            result[f"{k}/{group}"]=dict(arms=arms,quadrants=quadrant_sum(xs,t,e["all_patch"][k][idx]))
    info=dict(frames=len(commits),read_frames=int((~commits).sum()),schedule=meta["schedule"],
              vector_results=result,spatial_ranking_proxy=feature_priority(folder,np.asarray(meta["raw_ids"]),commits,e))
    return info,(poses,gt,commits,e)


def check_transfer(cal,test):
    poses,gt,commits,e=test
    _,_,cal_commits,cal_e=cal
    out={}
    for name in SAMPLED:
        a={k:fit_amplitude(cal_e[name][k][~cal_commits],cal_e["native"][k][~cal_commits]) for k in ["R_abs","t_abs"]}
        adjusted=scaled_pose(poses["base"],poses[name],a["R_abs"],a["t_abs"])
        R=so3(adjusted); teacher=so3(poses["native"])
        teacher_err=np.linalg.norm((teacher[~commits].inv()*R[~commits]).as_rotvec(),axis=1)
        arm_err=np.linalg.norm((teacher[~commits].inv()*so3(poses[name])[~commits]).as_rotvec(),axis=1)
        rms=lambda v:float(np.rad2deg(np.sqrt(np.mean(v*v))))
        out[name]=dict(fit_scalar=a,teacher_read_rotation_deg_before=rms(arm_err),
                       teacher_read_rotation_deg_after=rms(teacher_err),gt_before=score_poses(poses[name],gt),
                       gt_after=score_poses(adjusted,gt))
    return out


def quadrant_transfer(cal, test):
    """Combine four distinct conditional outputs in the tangent space of their common baseline."""
    _, _, cm, ce = cal
    poses, gt, tm, te = test
    base = poses["base"]
    rotation = so3(base)
    sums = {}
    gains = {}
    for kind in ("R_abs","t_abs"):
        xs = np.sum([ce[q][kind] for q in QUADS],axis=0)
        gains[kind] = fit_amplitude(xs[~cm],ce["native"][kind][~cm])
        sums[kind] = np.sum([te[q][kind] for q in QUADS],axis=0)
    result = {}
    for mode, gr, gt_ in (("sum",1.,1.),("average",.25,.25),("kitti_fit",gains["R_abs"],gains["t_abs"])):
        out = base.copy()
        out[:,:3,:3] = (rotation*Rotation.from_rotvec(gr*sums["R_abs"])).as_matrix()
        out[:,:3,3] += rotation.apply(gt_*sums["t_abs"])
        result[mode] = dict(
            rotation_gain=gr, translation_gain=gt_,
            rotation_vs_native=vector_stats(gr*sums["R_abs"][~tm],te["native"]["R_abs"][~tm]),
            translation_vs_native=vector_stats(gt_*sums["t_abs"][~tm],te["native"]["t_abs"][~tm]),
            gt_metrics=score_poses(out,gt))
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=DEFAULT)
    parser.add_argument('--schedule',default='two')
    args=parser.parse_args()
    data={};clips={}
    for base in sorted((args.root/"probes"/args.schedule).glob('*/*')):
        if not all((base/m/"meta.json").is_file() for m in REQUIRED):continue
        name=str(base.relative_to(args.root/"probes"/args.schedule))
        clips[name],data[name]=analyze(base)
    if 'kitti/09' not in data:raise RuntimeError("Missing fixed development trajectory")
    transfer={name:check_transfer(data['kitti/09'],obs) for name,obs in data.items()}
    qtransfer={name:quadrant_transfer(data['kitti/09'],obs) for name,obs in data.items()}
    obj=dict(protocol="Native 512x288 paired ordinary-frame conditional stage interventions. R_abs is log(Rbase^-1 Rarm), R_step is log(Dbase^-1 Darm) for adjacent camera rotations. t_abs is displacement in base camera axes, t_step is difference of local step translations. Vector scores compare arm-minus-base to native-minus-base; recovery=1-SSE(arm,target)/SSE(base,target), with negative permitted. All_patch is a separate goal for testing linear addition of four quadrant interventions. Two separated stages are intervened jointly, tangent-space additivity is an empirical approximation. Current-frame high-error occupancy uses the fraction of the residual-magnitude selector lying in each quadrant as a proxy for feature-error ordering; exact per-quadrant feature magnitudes were not archived. Top1 allows fractional ties; random chance is 0.25. Transfer applies one SO(3) perturbation gain and one translation perturbation gain fitted separately per selector over ordinary frames of kitti/09 with a teacher to rotation and translation corrections on all frames of each clip; native anchors remain identical. Quadrant sum transfer combines four separately evaluated arms on each frame. Output corrections in this diagnostic require teacher-corrected arm outputs; no cheap network or speed is implied.",
             clips=clips,transfer_from_kitti09=transfer,quadrant_transfer_from_kitti09=qtransfer)
    dest=args.root/'probe_analysis';dest.mkdir(exist_ok=True)
    tmp=dest/'pose_modes.tmp';tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(dest/'pose_modes.json')
    lines=['# 空间象限修复对位姿的作用','','共同提交历史，512×288。以两段均执行的相同干预为单位。K 为提交帧，R 为只读帧。','',
           '| 片段 | 比较 | 帧/边数 | 四象限和对原版方向余弦 | 四象限和的恢复率 | 四象限和对全patch的恢复率 | 象限两两反向比例 | 合向量长度／分量长度和 |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for name,c in clips.items():
        for key in ('R_abs/read','R_step/key_to_read','R_step/read_to_read','R_step/read_to_key','t_abs/read','t_step/any_read'):
            if key not in c['vector_results']:continue
            q=c['vector_results'][key]['quadrants']; v=q['sum_vs_native']
            lines.append(f"| {name} | {key} | {v['n']} | {v['global_cos']:.3f} | {v['recovery']*100:.1f}% | {q['sum_vs_all_patch']['recovery']*100:.1f}% | {q['percentage_opposing_quadrant_pairs']:.1f}% | {q['sum_norm_over_sum_individual_norms']:.3f} |")
    lines += ['', '恢复率按旋转/平移切空间误差平方和计算。0% 为复用基线，100% 为命中目标，负数表示偏离目标更多。两段之间的后续网络与干预本身均非线性。','',
              '| 片段 | 阶段起点 | 特征误差集中区与旋转收益排名相关 | 命中最大收益象限 | 与平移收益排名相关 |',
              '|---|---:|---:|---:|---:|']
    for n,c in clips.items():
        for stage,v in c['spatial_ranking_proxy'].items():
            lines.append(f"| {n} | {stage} | {v['R_abs']['mean_spearman']:.3f} | {v['R_abs']['top1_fractional_accuracy']*100:.1f}% | {v['t_abs']['mean_spearman']:.3f} |")
    lines+=['','“特征误差集中区”使用幅度最大 25% 位置的象限占比。第二段已受第一段修复影响。四象限随机命中率为25%。','',
            '| 序列 | 模式 | KITTI拟合旋转/平移系数 | 旋转RPE (°) 原→放大 | ATE (m) 原→放大 |',
            '|---|---|---|---|---|']
    for n,modes in transfer.items():
        for mode,v in modes.items():
            a,b=v['gt_before'],v['gt_after'];g=v['fit_scalar']
            lines.append(f"| {n} | {mode} | {g['R_abs']:.2f}/{g['t_abs']:.2f} | {a['rpe_rotation_deg']:.3f}→{b['rpe_rotation_deg']:.3f} | {a['ate_m']:.3f}→{b['ate_m']:.3f} |")
    lines+=['','系数只在 KITTI 09 用原版预测拟合，输出是对已有教师修复结果的外推诊断，无部署测速。每个片段分别仅48帧，切换边数量见表。']
    lines+=['','| 四象限组合 | 片段 | 旋转/平移系数 | 旋转恢复率 | 平移恢复率 | 真实旋转RPE (°) | 真实ATE (m) |',
            '|---|---|---:|---:|---:|---:|---:|']
    for name, modes in qtransfer.items():
        for mode, v in modes.items():
            lines.append(f"| {mode} | {name} | {v['rotation_gain']:.3f}/{v['translation_gain']:.3f} | {100*v['rotation_vs_native']['recovery']:.1f}% | {100*v['translation_vs_native']['recovery']:.1f}% | {v['gt_metrics']['rpe_rotation_deg']:.3f} | {v['gt_metrics']['ate_m']:.3f} |")
    lines+=['','四象限合成用到同一帧上的四次独立教师干预。系数为绝对位姿上的增量倍数，应用于所有帧后，再计算相邻帧指标。']
    tmp=dest/'pose_modes_md.tmp';tmp.write_text('\n'.join(lines)+'\n');tmp.replace(dest/'pose_modes.md')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':main()
