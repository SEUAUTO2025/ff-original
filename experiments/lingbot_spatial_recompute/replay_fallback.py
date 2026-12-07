"""CPU replay of a causal SO(3) risk gate followed by a second native read on selected frames."""
import argparse
from collections import Counter
import datetime
import fcntl
import json
import os
from pathlib import Path
import time
import zlib

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from score_runs import OUT, backproject, centroids, pose_score, sampled_pixels, sim3, transform, truth_cloud, targets

CAL=OUT/"closed_loop_calibration"
DEST=OUT/"causal_fallback"
NATIVE="fast_region.native"
CHEAP={"single":"differential.temporal_first_512","double":"differential.temporal_two_512"}
QUANTILES=(.90,.95,.975)
SEEDS=8
VERSION=1


def read(path):
    return json.loads(path.read_text())


def put(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(path)


def rmat(p):
    return Rotation.from_matrix(p[...,:3,:3]).as_matrix()


def mag(a):
    return np.rad2deg(Rotation.from_matrix(a).magnitude())


def quantile(x,w,q):
    i=np.argsort(x,kind="stable")
    return float(x[i][np.searchsorted(np.cumsum(w[i]),q*w.sum())])


def thresholds():
    records=[c for c in read(CAL/"manifest.json")["clips"] if c["split"]=="train"]
    assert len(records)==24
    counts=Counter(c["dataset"] for c in records)
    aa=[]; ss=[]; ww=[]
    for c in records:
        with np.load(CAL/c["path"]) as f:
            ids=f["frame_id"];r=rmat(f["pred_approx_c2w"])
        previous=r[:-2].transpose(0,2,1)@r[1:-1]
        curr=r[1:-1].transpose(0,2,1)@r[2:]
        good=(np.diff(ids)[:-1]==1)&(np.diff(ids)[1:]==1)
        a=mag(previous[good].transpose(0,2,1)@curr[good]);s=mag(previous[good])
        aa.extend(a);ss.extend(s);ww.extend([1/(len(a)*counts[c["dataset"]])]*len(a))
    a,s,w=map(np.asarray,(aa,ss,ww));floor=max(quantile(s,w,.5),1e-6)
    gates={}
    for name,values in (("abs",a),("rel",a/(s+floor))):
        for q in QUANTILES:
            gates[f"{name}_q{100*q:g}"]=dict(kind=name,threshold=quantile(values,w,q))
    return dict(version=VERSION,source="Only the 24 training scenes in the closed-loop calibration manifest; no GT or native predictions in threshold fitting. The collector archived ordinary frames, so only source-consecutive triples of three ordinary frames are used. Quantiles are weighted equally across dataset, scene, then triples. Thresholds are shared by every scene and both fast policies and are never refit on external data.",calibration_scenes=24,source_consecutive_triples=len(a),baseline="temporal_two_512",primary="abs_q95",relative_denominator_floor_deg=floor,gates=gates)


def choose(cheap,native,keys,gate,floor):
    emitted=np.empty_like(cheap)
    fired=np.zeros(len(keys),dtype=bool)
    risk=np.full(len(keys),np.nan)
    for t in range(len(keys)):
        cand=cheap[t]
        if t>=2 and not keys[t]:
            previous=emitted[t-2].T@emitted[t-1];current=emitted[t-1].T@cand
            accel=float(mag(previous.T@current))
            value=accel if gate["kind"]=="abs" else accel/(float(mag(previous))+floor)
            risk[t]=value
            if value>gate["threshold"]:
                fired[t]=True
                cand=native[t]
        emitted[t]=cand
    return fired,risk


class Cloud:
    def __init__(self,scene,ids,gt,keys,paths,poses):
        with np.load(paths[0]/"depth_samples.npz") as z:
            sampled=tuple(int(i) for i in z["ids"])
        self.ind=np.asarray(sampled)-ids[0]; self.cache={}
        gt_depth, self.truth=truth_cloud(scene,tuple(ids),sampled)
        self.tree=cKDTree(self.truth)
        self.world=[]
        scale,r,t=sim3(poses[0][keys,:3,3],gt[keys,:3,3])
        x,y,_,_=sampled_pixels()
        dense0=None
        for path,pp in zip(paths,poses):
            aligned=pp.copy()
            aligned[:,:3,3]=transform(pp[:,:3,3],scale,r,t)
            aligned[:,:3,:3]=r@rmat(pp)
            with np.load(path/"depth_samples.npz") as z:
                np.testing.assert_array_equal(z["ids"],sampled)
                dense=z["depth"]; intr=z["intrinsics"]
                if dense0 is None:
                    dense0,ki0=dense[keys[self.ind]],intr[keys[self.ind]]
                else:
                    np.testing.assert_array_equal(dense0,dense[keys[self.ind]])
                    np.testing.assert_array_equal(ki0,intr[keys[self.ind]])
            ww=[]
            for i,g,d,k in zip(self.ind,gt_depth,dense,intr):
                mask=g>0
                depth=d[mask].astype(float)*scale
                assert np.isfinite(depth).all() and np.all(depth>0)
                ww.append(backproject(x[mask],y[mask],depth,k,aligned[i]))
            self.world.append(ww)

    def get(self,fired):
        bits=fired[self.ind]
        key=bits.tobytes()
        if key not in self.cache:
            points=centroids([self.world[int(use)][j] for j,use in enumerate(bits)])
            p=np.mean(self.tree.query(points,workers=1,distance_upper_bound=.05)[0]<.05)
            r=np.mean(cKDTree(points).query(self.truth,workers=1,distance_upper_bound=.05)[0]<.05)
            self.cache[key]=100*2*p*r/max(p+r,1e-15)
        return self.cache[key]


def score_prediction(fired,cheap,native,gt,keys,cloud,sec):
    pp=np.where(fired[:,None,None],native,cheap)
    metrics,_,_,_,rt,rr=pose_score(pp,gt)
    for label,mask in (("ordinary_pair",~keys[1:]&~keys[:-1]),("key_boundary",keys[1:]^keys[:-1])):
        if mask.any():
            metrics[f"{label}_rpe_deg"]=float(np.sqrt(np.mean(rr[mask]**2)))
            metrics[f"{label}_rpe_m"]=float(np.sqrt(np.mean(rt[mask]**2)))
    if cloud is not None:metrics["f1_5cm_pct"]=float(cloud.get(fired))
    if sec is not None:
        strategy_seconds=sec[0].sum()+sec[1][fired].sum()
        metrics["simulated_fps_upper"]=float(len(fired)/strategy_seconds)
        metrics["simulated_s"]=float(strategy_seconds)
    return metrics


def pairs():
    for group in sorted((OUT/"runs").iterdir()):
        if not any(group.name.startswith(s+"_") for s in ("dev","transfer","test")):continue
        for label,pol in CHEAP.items():
            for fp in sorted((group/pol).glob("*/*/meta.json")):
                cheap=fp.parent;rel=cheap.relative_to(group/pol);native=group/NATIVE/rel
                if (native/"meta.json").exists():
                    yield group.name,label,str(rel),cheap,native
    root=OUT/"probes/two"
    for fp in sorted(root.glob("*/*/base/meta.json")):
        folder=fp.parent.parent
        if (folder/"native/meta.json").exists():
            yield "probe_48_untimed","double",str(folder.relative_to(root)),folder/"base",folder/"native"


def evaluate_pair(group,label,scene,cheap_path,native_path,gates):
    m=read(cheap_path/"meta.json");n=read(native_path/"meta.json")
    for k in ("sequence","raw_ids","warmup_start","commit_ids","frames"):
        if m[k]!=n[k]:raise ValueError(f"Unpaired {group}/{scene}: {k}")
    ids=np.array(m["raw_ids"]);keys=np.isin(ids,m["commit_ids"])
    assert np.array_equal(np.diff(ids),np.ones(len(ids)-1)) and keys.any()
    short=(group=="probe_48_untimed")
    if short and (m["resolution"]!=[512,288] or m["schedule"]!="two"):
        raise ValueError("Wrong paired probe")
    cheap=np.load(cheap_path/"poses.npy");native=np.load(native_path/"poses.npy")
    np.testing.assert_array_equal(cheap[keys],native[keys],err_msg="Different committed neural key poses")
    if not short and (cheap_path/"timing.npz").is_file() and (native_path/"timing.npz").is_file():
        sec=[np.load(p/"timing.npz")["seconds"] for p in (cheap_path,native_path)]
    else:sec=None
    gt,_=targets(scene,tuple(ids))
    cloud=None
    if scene.startswith("7scenes/"):
        cloud=Cloud(scene,ids,gt,keys,(cheap_path,native_path),(cheap,native))
    q0,q1=rmat(cheap),rmat(native)
    no=np.zeros(len(keys),dtype=bool); all_reads=~keys
    baseline=score_prediction(no,cheap,native,gt,keys,cloud,sec)
    native_score=score_prediction(all_reads,cheap,native,gt,keys,cloud,None)
    if sec:
        native_score["measured_fps"]=float(len(keys)/sec[1].sum())
        baseline["measured_fps"]=float(len(keys)/sec[0].sum())
    if not short:
        for path,score in ((cheap_path,baseline),(native_path,native_score)):
            archived=path/"spatial_quality.json"
            if archived.exists():
                prior=read(archived)
                for k in ("ate_m","rpe_rotation_deg","ordinary_pair_rpe_deg","f1_5cm_pct"):
                    if k in prior:np.testing.assert_allclose(score[k],prior[k],rtol=5e-6,atol=2e-6)
    eligible=~keys & (np.arange(len(keys))>=2)
    err=mag(q0.transpose(0,2,1)@q1)
    n_top=max(1,int(np.ceil(.1*eligible.sum())))
    ix=np.flatnonzero(eligible);top=ix[np.argsort(err[ix],kind="stable")[-n_top:]]
    seed=zlib.crc32((group+"|"+scene).encode())
    # Fixed shuffled candidate orders give nested budgets, identical for all policies on this clip.
    orders=[np.random.default_rng(np.random.SeedSequence([52116,seed,s])).permutation(ix) for s in range(SEEDS)]
    budget_cache={};metrics_cache={};arms={}
    for gate_name,spec in gates["gates"].items():
        fired,_=choose(q0,q1,keys,spec,gates["relative_denominator_floor_deg"])
        count=int(fired.sum());b=fired.tobytes()
        if b not in metrics_cache:metrics_cache[b]=score_prediction(fired,cheap,native,gt,keys,cloud,sec)
        if count not in budget_cache:
            rows=[]
            for order in orders:
                mask=no.copy();mask[order[:count]]=True
                score=score_prediction(mask,cheap,native,gt,keys,cloud,sec)
                score["teacher_top10_recall"]=float(mask[top].mean())
                rows.append(score)
            budget_cache[count]=dict(mean={k:float(np.mean([a[k] for a in rows])) for k in rows[0]},
                                     sd={k:float(np.std([a[k] for a in rows],ddof=1)) for k in rows[0]})
        arms[gate_name]=dict(fallback_count=count,fallback_fraction_all=count/len(keys),
                             fallback_ids=ids[fired].tolist(),gt_and_timing=metrics_cache[b],
                             teacher_top10_recall=float(fired[top].mean()),same_budget_random=budget_cache[count])
    return dict(version=VERSION,group=group,policy=label,sequence=scene,frames=len(ids),eligible_reads=int(eligible.sum()),
                commit_ids=ids[keys].tolist(),raw_ids=ids.tolist(),scores=dict(cheap=baseline,native=native_score),
                source_dirs=[str(cheap_path),str(native_path)],timed=sec is not None,
                calibration=dict(primary=gates["primary"],relative_floor=gates["relative_denominator_floor_deg"]),
                teacher_tail_ids=ids[top].tolist(),arms=arms)


def summary(rows,gates):
    lines=["# 因果姿态触发补算的回放","",
           f"主阈值为训练校准的绝对相邻旋转增量差95分位（{gates['gates']['abs_q95']['threshold']:.2f}°），随机对照每片段同样补算帧数，8个固定种子。速度上限为原廉价推理实测耗时加触发帧再跑原版的实测耗时，未包括判定和切换开销。","",
           "| 组 | 模型／片段 | 补算数 | GT旋转RPE (°) 廉价→触发／随机 | ATE (m) 廉价→触发／随机 | F1@5cm (%) 廉价→触发／随机 | 廉价实测→补算模拟上限 FPS |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for z in rows:
        ac=z["arms"][gates["primary"]];cheap=z["scores"]["cheap"];a=ac["gt_and_timing"];b=ac["same_budget_random"]["mean"]
        def fmt(k,digits):
            return f"{cheap[k]:.{digits}f}→{a[k]:.{digits}f}／{b[k]:.{digits}f}" if k in a else "—"
        speed=f"{cheap['measured_fps']:.2f}→{a['simulated_fps_upper']:.2f}" if z["timed"] else "无逐帧计时"
        lines.append(f"| {z['group']} | {z['policy']} / {z['sequence']} | {ac['fallback_count']}/{z['frames']} | {fmt('rpe_rotation_deg',3)} | {fmt('ate_m',3)} | {fmt('f1_5cm_pct',2)} | {speed} |")
    lines+=["","F1统一按两条轨迹逐位相同的关键帧中心做一次Sim(3)对齐后融合；各阈值的已发帧选择、普通帧相邻边、关键帧边及相同预算随机的均值/标准差分别保存于各个片段JSON。可疑朝向以廉价模型相对原版的逐帧SO(3)角度作事后诊断，其最差10%从未输入路由。训练目标窗只含普通帧，阈值只使用源帧连续的三元组。"]
    tmp=DEST/"report.tmp";tmp.write_text("\n".join(lines)+"\n");tmp.replace(DEST/"report.md")


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--watch",action="store_true")
    args=parser.parse_args()
    DEST.mkdir(exist_ok=True,parents=True)
    with (DEST/".replay.lock").open("a") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        g=thresholds()
        pinned=DEST/"thresholds.json"
        if pinned.exists() and read(pinned)!=g:raise ValueError("Gate specification changed after preregistration")
        if not pinned.exists():put(pinned,g)
        print("Frozen calibration thresholds",g["gates"],flush=True)
        errors={}; last_seen=None
        while True:
            rows=[];todo=list(pairs());failed={}
            for group,label,scene,cheap,native in todo:
                shard=DEST/"pairs"/group/label/(scene+".json")
                if not shard.exists():
                    try:
                        z=evaluate_pair(group,label,scene,cheap,native,g)
                        put(shard,z)
                        a=z["arms"][g["primary"]];print(group,label,scene,a["fallback_count"],"fallbacks, RPE",a["gt_and_timing"]["rpe_rotation_deg"],flush=True)
                    except Exception as exc:
                        import traceback
                        traceback.print_exc()
                        failed[str(shard)]=str(exc)
                        continue
                rows.append(read(shard))
            signature=(len(todo),len(rows),tuple(sorted(failed)))
            if signature!=last_seen:
                summary(rows,g);last_seen=signature
                put(DEST/"status.json",dict(phase="monitoring" if args.watch else "scored",pairs=len(rows),failed=failed,
                     updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
            if not args.watch:break
            state=OUT/"status.json"
            if state.is_file() and read(state).get("phase","").startswith("finished"):
                if failed and errors!=failed:
                    errors=failed;time.sleep(10);continue
                put(DEST/"status.json",dict(phase="main_queue_finished",pairs=len(rows),failed=failed,
                    updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
                break
            time.sleep(15)


if __name__=="__main__":main()
