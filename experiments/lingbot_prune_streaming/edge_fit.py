"""Calibration-only temporal supervision with equal static and edge protocols across arms."""
import collections
import hashlib
import json
from pathlib import Path

import torch

from fit_history import CHANNELS, PRIOR, SPECIAL, STATIC_RIDGE, load_data, write_json
from history_map import OUT as HISTORY, ROOT

OUT = HISTORY.parent/"edge"


def moments(x, y, prior, weights):
    gram = torch.zeros_like(prior)
    rhs = torch.zeros_like(prior)
    for section, weight in ((slice(0,SPECIAL),weights[0]),(slice(SPECIAL,None),weights[1])):
        a = x[:,section].reshape(-1,CHANNELS).double()
        b = y[:,section].reshape(-1,CHANNELS).double()
        w = weight / len(a)
        gram.addmm_(a.T,a,alpha=w)
        rhs.addmm_(a.T,b-a@prior,alpha=w)
    return gram,rhs


def scene_moments(scene, prior):
    x,y = scene["x"],scene["y"]
    sx,sy = scene["sx"],scene["sy"]
    t,k,_ = scene["pairs"]
    if t.numel() != 32:
        raise ValueError("This paired and shuffled calibration requires 32 target frames per scene")
    ref2 = torch.roll(k,16)
    assert torch.equal(k.sort().values,ref2.sort().values)
    assert torch.all(k!=ref2)
    row = {"static":moments(x[t],y[t],prior,(5/581,576/581))}
    for label,ref in (("paired",k),("shuffled",ref2)):
        row[label]=moments(sx[t]-sx[ref],sy[t]-sy[ref],prior,(.5,.5))
    return row


def solve(stats,prior,arm):
    def mean_of(tag, idx):
        return torch.stack([scene[tag][idx] for scene in stats],0).mean(0)
    gram=mean_of("static",0)
    rhs=mean_of("static",1)
    scale=0.
    if arm!="static":
        edge_gram=mean_of(arm,0)
        scale=(gram.diagonal().sum()/edge_gram.diagonal().sum()).item()
        # The coefficients sum to one, preserving the absolute regularization scale.
        gram.mul_(2/3).add_(edge_gram,alpha=scale/3)
        rhs.mul_(2/3).add_(mean_of(arm,1),alpha=scale/3)
    lam=STATIC_RIDGE*gram.diagonal().mean()
    gram.diagonal().add_(lam)
    W=(prior+torch.linalg.solve(gram,rhs)).float().contiguous()
    assert W.shape==(CHANNELS,CHANNELS) and torch.isfinite(W).all()
    return W,dict(edge_trace_scale=scale,ridge=lam.item())


def eval_pair(x,y,sx,sy,target,last,neighbors,weights):
    table={}
    for arm,W in weights.items():
        raw=x[target]@W-y[target]
        change = (sx[target]-sx[last])@W-(sy[target]-sy[last])
        row={}
        for key,section in (("special",slice(0,SPECIAL)),("patch",slice(SPECIAL,None))):
            err=raw[:,section]
            row[key+"_feature_mse"]=err.square().mean().item()
            row[key+"_neighbor_mse"]=(err[neighbors]-err[neighbors-1]).square().mean().item()
            row[key+"_true_edge_mse"]=change[:,section].square().mean().item()
        table[arm]=row
    return table


def aggregate(rows):
    by_scene=collections.defaultdict(list)
    for r in rows:
        by_scene[(r["dataset"],r["scene"])].append(r)
    out={}
    for metric in rows[0]["scores"]["static"]:
        out[metric]={}
        for arm in ("paired","shuffled"):
            ratios=[sum(r["scores"][arm][metric] for r in rr)/sum(r["scores"]["static"][metric] for r in rr)
                    for rr in by_scene.values()]
            out[metric][arm]=dict(mean_ratio=sum(ratios)/len(ratios),improved=sum(v<1 for v in ratios))
    return out


def early(weights):
    old=ROOT/"outputs/lingbot2_training_free"
    manifest=json.loads((old/"manifest.json").read_text())
    held={tuple(z) for z in manifest["ridge_holdout_scenes"]}
    rows=[]
    for i,rec in enumerate(manifest["calibration"]):
        if (rec["dataset"],rec["scene"]) not in held:
            continue
        s=torch.load(old/"features"/f"{i:03}.pt",mmap=True,map_location="cpu",weights_only=True)
        assert tuple(s.shape)==(25,30,21,1024)
        x,y=s[5].float(),s[11].float()
        scores={}
        for arm,w in weights.items():
            err=x@w-y
            row={}
            for name,section in (("special",slice(0,5)),("patch",slice(5,None))):
                # Available tokens are identical for all arms; these matrices act per token.
                curr=err[10:,section]; prev=err[9:-1,section]
                row[name+"_feature_mse"]=curr.square().mean().item()
                row[name+"_neighbor_mse"]=(curr-prev).square().mean().item()
            scores[arm]=row
        rows.append(dict(dataset=rec["dataset"],scene=rec["scene"],clip=i,scores=scores))
    return dict(rows=rows,scene_mean=aggregate(rows),clips=len(rows),scenes=len(held),
                note="All archived 5 special and 16 uniformly sampled image tokens, frames 10–29, dense writes. Same per-token deployment. Held scenes were excluded from the new fits. Old base ridge used this set for hyperparameters.")


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    data=load_data(HISTORY/"calibration")
    prior=torch.load(PRIOR,map_location="cpu",weights_only=True)[0].double()
    stats=[scene_moments(r,prior) for r in data]
    weights, meta = {},{}
    for arm in ("static","paired","shuffled"):
        weights[arm],meta[arm]=solve(stats,prior,arm)
    reference=torch.load(HISTORY/"map.pt",weights_only=True,map_location="cpu")["base"]
    maxerr=(reference-weights["static"]).abs().max().item()
    assert maxerr<2e-6,maxerr
    hashes={}
    for arm in ("paired","shuffled"):
        dest=OUT/f"{arm}.pt"
        tmp=dest.with_suffix(".tmp")
        torch.save([weights[arm]],tmp);tmp.replace(dest)
        hashes[arm]=hashlib.sha256(dest.read_bytes()).hexdigest()
    write_json(OUT/"ready.json",dict(cut=[5,10],calibration="sparse, six scenes, 192 real target frames",maps=hashes,
          static_off_maxdiff=maxerr,fit_params=meta,shuffle="cyclically roll reference IDs by 16 among each scene's 32 targets, preserving both endpoint marginals",
          loss="Static:edge 2:1. Static weights 5/581 and 576/581. Edge endpoints use 5 specials and 4 quadrant means with each group weight 1/2. Gram traces of static and edge normalized within training fold. Ridge 0.03 times mean Gram diagonal, prior 05_10_shared.pt. Both deploy one matrix; evaluation does not read a reference." ))
    print("weights ready",hashes,flush=True)
    rows=[]
    for i,held in enumerate(data):
        ss=stats[:i]+stats[i+1:]
        ws={arm:solve(ss,prior,arm)[0] for arm in weights}
        t,k,_=held["pairs"]
        scores=eval_pair(held["x"],held["y"],held["sx"],held["sy"],t,k,held["consecutive"],ws)
        rows.append(dict(dataset=held["dataset"],scene=held["scene"],scores=scores))
    write_json(OUT/"leave_one_scene_out.json",dict(rows=rows,scene_mean=aggregate(rows),
               note="Refit the static matrix and each alternative in the five training scenes, test the sixth; original prior may have seen other clips of those scenes. True-edge metrics compare two modeled outputs at true edge endpoints."))
    print("sparse LOO",aggregate(rows),flush=True)
    dense=early(weights);write_json(OUT/"dense_early_check.json",dense)
    print("dense short windows",dense["scene_mean"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    main()
