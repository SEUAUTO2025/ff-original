"""Counterfactual, fixed-budget quadrant routing on same-history read-only interventions."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from score_probe import score_clip

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"outputs/lingbot_spatial_recompute"
QUADS=[f"q{i}@.25" for i in range(4)]
PHASES=[f"pphase{i}@.25" for i in range(4)]
N_RANDOM=16


def proper(a):
    return Rotation.from_matrix(a.reshape(-1,3,3)).as_matrix().reshape(a.shape)


def angles(a):
    return Rotation.from_matrix(a.reshape(-1,3,3)).magnitude().reshape(a.shape[:-2])


def trajectory_cost(qposes,native):
    q=proper(qposes[...,:3,:3]);n=proper(native[:,:3,:3])
    native_step=n[:-1].transpose(0,2,1)@n[1:]
    qstep=q[:-1,:,None].swapaxes(-1,-2)@q[1:,None,:]
    paired=angles(native_step[:,None,None].swapaxes(-1,-2)@qstep)**2
    absolute=angles(n[:,None].swapaxes(-1,-2)@q)**2
    return paired,absolute


def dynamic(cost,commits):
    n=len(cost)+1
    idx=np.arange(4)
    best=np.zeros(4)
    if commits[0]:best[1:]=np.inf
    back=[]
    for i,edge in enumerate(cost,1):
        table=best[:,None]+edge
        prev=table.argmin(axis=0)
        best=table[prev,idx]
        if commits[i]:best[1:]=np.inf
        back.append(prev)
    states=np.empty(n,dtype=int);states[-1]=best.argmin()
    for t in range(n-1,0,-1):
        states[t-1]=back[t-1][states[t]]
    return states


def load_common(folder,patterns):
    needed=["base","native",*patterns]
    available=[p.name for p in folder.iterdir() if (p/"meta.json").exists()]
    if not all(name in available for name in needed):
        return None
    optional=["uniform@.25","pgrid@.25","change@.25","all_patch"]
    names=needed+[name for name in optional if name in available]
    meta=json.loads((folder/"native/meta.json").read_text())
    ids=np.asarray(meta["raw_ids"],dtype=int)
    manifest=json.loads(Path(meta["manifest"]).read_text())
    commits=np.isin(ids,meta["commit_ids"])
    poses={};depth={}
    for n in names:
        m=json.loads((folder/n/"meta.json").read_text())
        if any(m[k]!=meta[k] for k in ("raw_ids","commit_ids","schedule","resolution","manifest","warmup_start")):
            raise ValueError(f"Non-paired input {folder}/{n}")
        poses[n]=np.load(folder/n/"poses.npy")
        if manifest["dataset"]=="7scenes":
            with np.load(folder/n/"depth_samples.npz") as f:
                depth[n]={k:f[k] for k in f.files}
    if meta["resolution"]!=[512,288] or not np.all(np.diff(ids)==1):
        raise ValueError("Expected native consecutive frames")
    for n in names:
        np.testing.assert_allclose(poses[n][commits],poses["native"][commits],atol=2e-5,rtol=1e-5)
        if depth:
            np.testing.assert_array_equal(depth[n]["ids"],depth["native"]["ids"])
            jj=np.isin(depth[n]["ids"],meta["commit_ids"])
            for key in ("depth","intrinsics"):
                np.testing.assert_allclose(depth[n][key][jj],depth["native"][key][jj],atol=2e-5,rtol=1e-5)
    gt=np.load(manifest["gt"])[ids]
    return ids,commits,manifest,poses,depth,gt


def change_route(folder,ids,commits,family):
    path=folder/("change@.25" if family=="quadrant" else "pchange@.25")/"route.npz"
    if not path.exists():return None
    with np.load(path) as z:
        np.testing.assert_array_equal(z["raw_ids"],ids[~commits])
        stage_index=np.flatnonzero(z["stage_start"]==5).item()
        p=z["patch_ids"][:,stage_index].astype(int)
    quad=(2*(p//32>=9).astype(int)+(p%32>=16).astype(int) if family=="quadrant"
          else 2*((p//32)%2)+p%2)
    counts=np.stack([(quad==i).sum(axis=1) for i in range(4)],axis=1)
    result=np.zeros(len(ids),dtype=int);result[~commits]=counts.argmax(axis=1)
    return result


def score_traj(p,d,ids,commits,m,gt):
    pose,aligned,(scale,_,_),_,_,_=score_clip.pose_score(p,gt)
    ans=dict(pose)
    if d is not None:
        metrics=score_clip.depth_score(d,ids,m["images"],gt,aligned,scale,set(ids[commits]),"quadrant_mixture")
        cloud=metrics["cloud_trajectory_sim3"]
        ans.update(f1_05_percent=cloud["f1_05_percent"],f1_25_percent=cloud["f1_25_percent"],
                   depth_frames=metrics["frames"])
    return ans


def report_path(folder,family):
    patterns=QUADS if family=="quadrant" else PHASES.copy()
    if family=="phase" and not (folder/PHASES[2]/"meta.json").is_file():
        patterns[2]="pgrid@.25"
    data=load_common(folder,patterns)
    if not data:return None
    ids,commits,m,poses,depth,gt=data
    indices=np.arange(len(ids)); qpose=np.stack([poses[q] for q in patterns],axis=1)
    if family=="phase" and PHASES[2] in poses and "pgrid@.25" in poses:
        np.testing.assert_allclose(poses[PHASES[2]],poses["pgrid@.25"],atol=2e-5,rtol=1e-5)
        if depth:
            np.testing.assert_allclose(depth[PHASES[2]]["depth"],depth["pgrid@.25"]["depth"],atol=2e-5,rtol=1e-5)
    edges,absolute=trajectory_cost(qpose,poses["native"])
    choices={};ref={}
    dp=dynamic(edges,commits)
    ab=absolute.argmin(1);ab[commits]=0
    diag=edges[:,np.arange(4),np.arange(4)].sum(0)
    fix=int(diag.argmin());best=np.full(len(ids),fix);best[commits]=0
    choices["DP_native_adjacent"]=dp;choices["native_absolute"]=ab;choices["best_fixed_native"]=best
    change=change_route(folder,ids,commits,family)
    if change is not None:choices["first_gap_change_vote"]=change
    for index in range(4):
        r=np.full(len(ids),index);r[commits]=0;choices[f"fixed_q{index}"]=r
    for seed in range(N_RANDOM):
        r=np.random.default_rng(25103+seed).integers(0,4,len(ids));r[commits]=0
        choices[f"random_seed_{seed}"]=r
    qdepth={}
    if depth:
        dense_ids=depth["native"]["ids"]
        drows=np.searchsorted(ids,dense_ids)
        for k in ("depth","confidence","intrinsics"):
            qdepth[k]=np.stack([depth[q][k] for q in patterns],axis=1)
    qa={}
    for label,route in choices.items():
        assert route.shape==ids.shape and not np.any(route[commits])
        edge=edges[np.arange(len(ids)-1),route[:-1],route[1:]]
        p=qpose[indices,route]
        dense=None
        if depth:
            dense={"ids":dense_ids,**{k:a[np.arange(len(drows)),route[drows]] for k,a in qdepth.items()}}
        ans=score_traj(p,dense,ids,commits,m,gt)
        ans["teacher_rpe_deg"]=float(np.degrees(np.sqrt(edge.mean())))
        ans["teacher_absolute_read_rms_deg"]=float(np.degrees(np.sqrt(absolute[indices[~commits],route[~commits]].mean())))
        ans["chosen_read_quadrants"]=np.bincount(route[~commits],minlength=4).tolist()
        ans["route"]=route.tolist()
        qa[label]=ans
    assert all(qa["DP_native_adjacent"]["teacher_rpe_deg"]<=v["teacher_rpe_deg"]+1.e-8 for v in qa.values())
    assert all(qa["native_absolute"]["teacher_absolute_read_rms_deg"]<=v["teacher_absolute_read_rms_deg"]+1.e-8 for v in qa.values())
    for mode in ("base","native","all_patch","uniform@.25","pgrid@.25","change@.25"):
        if mode not in poses:continue
        v=score_traj(poses[mode],depth.get(mode),ids,commits,m,gt)
        # Direct native-vs-arm angular difference. The poses share the same camera gauge.
        d,a=trajectory_cost(poses[mode][:,None],poses["native"])
        v["teacher_rpe_deg"]=float(np.degrees(np.sqrt(d.mean())))
        v["teacher_absolute_read_rms_deg"]=float(np.degrees(np.sqrt(a[~commits].mean())))
        ref[mode]=v
    randoms=[v for k,v in qa.items() if k.startswith("random_seed_")]
    metrics=[k for k in randoms[0] if k not in ("route","chosen_read_quadrants","depth_frames")]
    qa["random_mean"]={k:float(np.mean([v[k] for v in randoms])) for k in metrics}
    qa["random_seed_sd"]={k:float(np.std([v[k] for v in randoms],ddof=1)) for k in metrics}
    return dict(frames=len(ids),read_frames=int((~commits).sum()),ids=ids.tolist(),
                commits=ids[commits].tolist(),patterns=patterns,best_fixed_pattern=fix,routes=qa,references=ref,
                **({"best_fixed_quadrant":fix} if family=="quadrant" else {"best_fixed_phase":fix}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=OUT)
    parser.add_argument("--schedule",default="two")
    parser.add_argument("--family",choices=("both","quadrant","phase"),default="both")
    args=parser.parse_args()
    # Every mixed arm scores exactly the same source GT pixel grid. Cache disk/decode only.
    registered=score_clip.registered_samples_for_image
    cache={}
    def cached(path,u,v):
        key=str(path)
        if key not in cache:cache[key]=registered(path,u,v)
        return cache[key]
    score_clip.registered_samples_for_image=cached
    for family in (("quadrant","phase") if args.family=="both" else (args.family,)):
        run_family(args,family)


def run_family(args,family):
    root=args.root/"probes"/args.schedule;dest=args.root/"probe_analysis"
    results={}
    for p in sorted(root.glob("*/*")):
        if not p.is_dir():continue
        name=str(p.relative_to(root))
        clip=report_path(p,family)
        if clip:
            results[name]=clip
            print(family,name,{k:round(clip["routes"][k]["rpe_rotation_deg"],3) for k in ("DP_native_adjacent","native_absolute","best_fixed_native","random_mean")},flush=True)
    protocol="All arms on the identical dense native commit history. On each read, both approximate stage endpoints in the same fixed image quadrant are conditionally repaired with exact teacher values. Q0..3 outputs may be spliced on read-only frames. DP minimizes sum of squared geodesic angles of adjacent rel rot vs native across the entire track (future + teacher); per-frame oracle minimizes absolute camera rotation error to native on each read separately. Best fixed quadrant minimizes trajectory teacher RPE (clip-specific and optimistic). Seeded random chooses a fresh quadrant per read, showing mean±sample SD over 16 fixed seeds. first_gap_change_vote takes the majority quadrant among the top25% selected stage-5 patches under the existing cheap frame-to-key feature change, lower quadrant ID breaks ties. No stage-12 signal is used. All quartet routes use identical 25% patch budget for both gaps, full compute on keyframes. Distributed uniform@.25 uses the exact same token count arranged over the image. GT scores use the existing scene trajectory Sim3 evaluation, recomputed per complete merged trajectory. Indoor 5/25cm F1 uses whichever depths, intrinsics and poses correspond to that exact route at every phase-rotated sampled frame. Neither native nor GT chooses a deployable mask here. The F1 diagnostic uses trajectory Sim3 rather than full-sequence geometry ICP. Training and output timing are out of scope."
    if family=="phase":
        protocol=protocol.replace("the same fixed image quadrant","one common phase of every 2x2 cell").replace("Q0..3","The four globally dispersed phase").replace("quadrant","phase").replace("top25% selected stage-5 patches","one per-cell highest-change stage-5 patch, if pchange@.25 was captured")
        protocol+=" Phase p indexes in-cell row 2*(y modulo 2)+(x modulo 2). Phase 2 equals pgrid@.25 and is substitutable. All four patterns have identical per-cell coverage. Only the 2x2 sampling offset changes."
    dest.mkdir(exist_ok=True,parents=True)
    tmp=dest/(f"{family}_routing.{os.getpid()}.tmp");tmp.write_text(json.dumps(dict(protocol=protocol,family=family,clips=results),indent=2,allow_nan=False));tmp.replace(dest/(family+"_routing.json"))
    lines=["# 只读帧逐帧选择象限的反事实","","两段均以25%相同象限做教师修复。相邻旋转oracle可见完整原版预测和未来帧，绝对旋转oracle只看当帧原版预测。均用完整拼接轨迹重算GT和点云。","",
           "| 场景 | 路由 | 对原版相邻旋转 (°) | GT相邻旋转 (°) | GT ATE (m) | GT相邻平移 (m) | 5cm F1 (%) |","|---|---|---:|---:|---:|---:|---:|"]
    if family=="phase":
        lines[0]="# 每个2×2格保留相同方位的一个点，逐帧选择采样方位"
        lines[2]="四种方位始终覆盖整张18×32网格，预算均为25%。相邻旋转oracle可见完整原版预测和未来帧，绝对旋转oracle只看当帧原版预测。均用完整拼接轨迹重算GT和点云。"
    for name,clip in results.items():
        for label in ("native","base","best_fixed_native","random_mean","first_gap_change_vote","change@.25","uniform@.25","pgrid@.25","native_absolute","DP_native_adjacent"):
            v=clip["routes"].get(label,clip["references"].get(label))
            if v is None:continue
            f1=f"{v['f1_05_percent']:.2f}" if "f1_05_percent" in v else "—"
            if label=="best_fixed_native":label+=f" ({clip['patterns'][clip['best_fixed_pattern']]})"
            lines.append(f"| {name} | {label} | {v['teacher_rpe_deg']:.3f} | {v['rpe_rotation_deg']:.3f} | {v['ate_m']:.3f} | {v['rpe_translation_m']:.3f} | {f1} |")
    lines+=["","随机值为16个逐帧独立路由的均值。F1沿用片段轨迹的Sim(3)及48帧中的12张深度抽样。每帧选择的采样位置和各随机种子的结果保留在JSON。"]
    tmp=dest/(f"{family}_routing_md.{os.getpid()}.tmp");tmp.write_text("\n".join(lines)+"\n");tmp.replace(dest/(family+"_routing.md"))


if __name__=="__main__":main()
