"""Fit a static gap map and its causal temporal-increment adapter from exact teacher states."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

from history_map import CHANNELS, OUT, ROOT, SPECIAL, SpatialSummary, estimate_delta

PRIOR = ROOT/"outputs/lingbot2_training_free/maps/05_10_shared.pt"
RANK = 16
STATIC_RIDGE = .03
DELTA_RIDGE = .1


def write_json(path, data):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, indent=2,allow_nan=False)+"\n")
    os.replace(temp,path)


def pairs_for(record, step):
    keys = record.get("committed_ids")
    if keys is None:
        keys = list(range(8)) + list(range(8,record["frames"],step))
    if isinstance(keys,dict):
        keys = keys["sparse"]
    keys = sorted(keys)
    positions = {raw:i for i,raw in enumerate(record["target"])}
    rows = []
    for raw in record["fit_target"]:
        history = [k for k in keys if k<raw]
        if len(history)<2 or any(k not in positions for k in history[-2:]):
            raise ValueError(f"Incomplete real commit history for {record['scene']} at {raw}")
        rows.append([positions[t] for t in (raw,history[-1],history[-2])])
    return torch.tensor(rows,dtype=torch.long).T.contiguous()


def load_data(source):
    c = json.loads((source/"protocol.json").read_text())
    records = c["records"]
    summary = SpatialSummary("cpu",sampled=True)
    data = []
    for i,r in enumerate(records):
        p = source/f"sparse_{i}.pt"
        if not p.exists():
            p = source/"samples"/p.name
        x,y = torch.load(p,map_location="cpu",weights_only=True)
        x,y = x.float(), y.float()
        if x.shape != (len(r["target"]),69,CHANNELS) or x.shape!=y.shape:
            raise ValueError(f"Invalid calibration shapes at {p}")
        pairs = pairs_for(r,c["schedules"]["sparse"])
        raw = r["fit_target"]
        consecutive = [j for j in range(1,len(raw)) if raw[j] == raw[j-1]+1]
        data.append(dict(x=x,y=y,sx=summary.reduce(x),sy=summary.reduce(y),pairs=pairs,
                         consecutive=torch.tensor(consecutive,dtype=torch.long),
                         dataset=r['dataset'],scene=r['scene']))
    return data


def static_map(data, prior):
    gram = torch.zeros_like(prior)
    rhs = torch.zeros_like(prior)
    for r in data:
        t = r["pairs"][0]
        for section,weight in ((slice(0,SPECIAL),5/581),(slice(SPECIAL,None),576/581)):
            x = r["x"][t,section].reshape(-1,CHANNELS).double()
            y = r["y"][t,section].reshape(-1,CHANNELS).double()
            f = weight/(len(x)*len(data))
            gram.addmm_(x.T,x,alpha=f)
            rhs.addmm_(x.T,y-x@prior,alpha=f)
    lam = STATIC_RIDGE * gram.diagonal().mean()
    gram.diagonal().add_(lam)
    return (prior+torch.linalg.solve(gram,rhs)).float().contiguous()


def fit(data, prior):
    base = static_map(data,prior)
    weights = dict(base=base)
    for name,s in (("special",slice(0,SPECIAL)),("patch",slice(SPECIAL,None))):
        dx,dy = [],[]
        for scene in data:
            t,k,_ = scene["pairs"]
            dx.append((scene["sx"][t,s]-scene["sx"][k,s]).reshape(-1,CHANNELS))
            dy.append((scene["sy"][t,s]-scene["sy"][k,s]).reshape(-1,CHANNELS))
        x = torch.cat(dx).double()
        y = torch.cat(dy).double() - x @ base.double()
        # Limit calibration capacity and shrink directions with small observed increments.
        eigen,vectors = torch.linalg.eigh(x.T@x)
        v = vectors[:, -RANK:].contiguous()
        e = eigen[-RANK:].clamp_min(1e-12)
        z = x @ v
        w = (z.T @ y)/(e+DELTA_RIDGE*e.mean())[:,None]
        weights[name+"_in"], weights[name+"_out"] = v.float(), w.float()
    return weights


def score(scene, weights):
    spatial = SpatialSummary("cpu",sampled=True)
    t,k,k2 = scene["pairs"]
    sx,sy = scene["sx"],scene["sy"]
    base = weights["base"]
    y = scene["y"][t]
    pred0 = scene["x"][t] @ base
    target = sy[t]-sy[k]
    base_increment = (sx[t]-sx[k]) @ base
    rows={}
    for mode,key in (("off",k),("last",k),("lag2",k2)):
        adjustment = torch.zeros_like(sy[t]) if mode=="off" else estimate_delta(sx[t]-sx[key],weights)
        pred = pred0 + spatial.expand(adjustment)
        row={}
        for name,s in (("special",slice(0,SPECIAL)),("patch",slice(SPECIAL,None))):
            row[name+"_feature_mse"]=(pred[:,s]-y[:,s]).square().mean().item()
            row[name+"_increment_mse"]=(base_increment[:,s]+adjustment[:,s]-target[:,s]).square().mean().item()
            # Different from fitting a single increment relative to an uncorrected key:
            # both adjacent output states carry their own corrections under deployment.
            a=scene["consecutive"]
            err=pred[:,s]-y[:,s]
            row[name+"_live_neighbor_mse"]=(err[a]-err[a-1]).square().mean().item()
        rows[mode]=row
    return rows


def early_validation(weights,out):
    """The old archive contains all special tokens, but only 16 of our 64 patch samples."""
    import collections
    old = ROOT/"outputs/lingbot2_training_free"
    manifest = json.loads((old/"manifest.json").read_text())
    hold = {tuple(k) for k in manifest["ridge_holdout_scenes"]}
    rows = []
    groups = collections.defaultdict(list)
    for i,rec in enumerate(manifest["calibration"]):
        key = (rec["dataset"],rec["scene"])
        if key not in hold:
            continue
        states = torch.load(old/"features"/f"{i:03}.pt",mmap=True,map_location="cpu",weights_only=True)
        assert tuple(states.shape) == (25,30,21,1024)
        x,y = states[5,:,:SPECIAL].float(),states[11,:,:SPECIAL].float()
        t = torch.arange(10,30)
        static = x @ weights["base"]
        row = {}
        for mode,lag in (("off",0),("last",1),("lag2",2)):
            diff = x[t] - x[t-lag]
            increment = (diff @ weights["special_in"]) @ weights["special_out"]
            delta_out = static[t] - static[t-1] + increment
            row[mode+"_feature"] = (static[t]+increment-y[t]).square().mean().item()
            row[mode+"_increment"] = (delta_out-(y[t]-y[t-1])).square().mean().item()
            prev_diff = x[t-1] - x[t-1-lag]
            prev_inc = (prev_diff @ weights["special_in"]) @ weights["special_out"]
            row[mode+"_live_neighbor"] = (delta_out-prev_inc-(y[t]-y[t-1])).square().mean().item()
        groups[key].append(row)
        rows.append(dict(dataset=key[0],scene=key[1],clip=i,scores=row))
    totals = {}
    for measure in ("feature","increment","live_neighbor"):
        for mode in ("last","lag2"):
            ratios = [sum(r[mode+"_"+measure] for r in rs)/sum(r["off_"+measure] for r in rs)
                      for rs in groups.values()]
            totals[mode+"_"+measure] = sum(ratios)/len(ratios)
    write_json(out/"early_special_check.json",dict(scenes=len(groups),clips=len(rows),
        frames_per_clip=20,rows=rows,mean_scene_ratios=totals,
        note="Archived native inputs and exits, all 5 exact special tokens on frames 10–29, all frames committed. Excludes patch features because only 16 of 576 old patch samples were retained. The 22 scenes were withheld from both new estimators but previously selected the old matrix ridge coefficient."))
    print("Dense early-history special-token temporal/feature ratios",totals,flush=True)


def run(source,out,diagnostics=True,diagnostics_only=False):
    out.mkdir(parents=True, exist_ok=True)
    data = load_data(source)
    if len(data)!=6 or len({r['scene'] for r in data})!=len(data):
        raise ValueError("Expected six distinct calibration scenes")
    prior=torch.load(PRIOR,map_location="cpu",weights_only=True)[0].double()
    if diagnostics_only:
        weights=torch.load(out/"map.pt",map_location="cpu",weights_only=True)
        if hashlib.sha256((out/"map.pt").read_bytes()).hexdigest()!=json.loads((out/"ready.json").read_text())["map_sha256"]:
            raise ValueError("Deployed weight fingerprint changed")
        diagnostics_report(data,prior,weights,out)
        return
    weights=fit(data,prior)
    tmp=out/"map.tmp"
    torch.save(weights,tmp)
    tmp.replace(out/"map.pt")
    ready = dict(cut=[5,10],source=str(source),scene_count=len(data),pairs=sum(r["pairs"].size(1) for r in data),
                 protocol_sha256=hashlib.sha256((source/"protocol.json").read_bytes()).hexdigest(),
                 map_sha256=hashlib.sha256((out/"map.pt").read_bytes()).hexdigest(),
                 rank=RANK,delta_ridge=DELTA_RIDGE,static_ridge=STATIC_RIDGE,schedules=["sparse"],
                 description="Static map fits teacher exit on fit_target only. Temporal residual is a rank-16 ridge fit of the teacher's change from the last real commit minus the static prediction of this change. Five specials and four sampled quadrant means, before updating current commit. Off is the same static map. Lag2 substitutes the second-last committed frame.")
    write_json(out/"ready.json",ready)
    print(ready,flush=True)
    if diagnostics:
        diagnostics_report(data,prior,weights,out)


def diagnostics_report(data,prior,weights,out):
    rows=[]
    for i,held in enumerate(data):
        w=fit([r for j,r in enumerate(data) if i!=j],prior)
        rows.append(dict(dataset=held["dataset"],scene=held["scene"],scores=score(held,w)))
    means={}
    for err in rows[0]["scores"]["off"]:
        means[err]={m:sum(r["scores"][m][err]/r["scores"]["off"][err] for r in rows)/len(rows)
                    for m in ("last","lag2")}
    write_json(out/"leave_one_scene_out.json", dict(rows=rows,mean_ratio_to_off=means,
               note="Both static map and adapter refit excluding each held scene. Old prior may have seen other chunks of that scene. Ratios equally weight scenes, and feature scores are proxies."))
    print("LOO mean ratio",means,flush=True)
    early_validation(weights,out)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source", type=Path,default=OUT/"calibration")
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--skip-diagnostics",action="store_true")
    parser.add_argument("--diagnostics-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(2)
    run(args.source,args.out,not args.skip_diagnostics,args.diagnostics_only)
