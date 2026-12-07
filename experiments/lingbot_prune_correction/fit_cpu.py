"""Isolated CPU fit and paired evaluation of interval maps for the 8-block layout."""
import collections
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from context_map import frame_features, coordinates, basis, apply_interval

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "outputs/lingbot2_training_free"
OUT = ROOT / "outputs/lingbot_prune_correction"
INTERVALS = [(6, 6), (8, 10)]
manifest = json.loads((OLD / "manifest.json").read_text())
records = manifest["calibration"]
scenes = [(r["dataset"], r["scene"]) for r in records]
domains = tuple(sorted({r["dataset"] for r in records}))
ridge_hold = {tuple(v) for v in manifest["ridge_holdout_scenes"]}


def split_sets():
    prior_train = sorted(set(scenes) - ridge_hold)
    outer = set()
    for domain in domains:
        group = [s for s in prior_train if s[0] == domain]
        group.sort(key=lambda s: hashlib.sha256(("correction-b8-20261204|" + s[1]).encode()).hexdigest())
        outer.update(group[:max(1, round(len(group) * .2))])
    return set(prior_train), outer


def indices(keys):
    return [i for i, s in enumerate(scenes) if s in keys]


def clip_weights(ids):
    counts = collections.Counter(scenes[i] for i in ids)
    domain_counts = collections.Counter(k[0] for k in counts)
    return torch.tensor([1.0 / (len(domain_counts) * domain_counts[scenes[i][0]] * counts[scenes[i]])
                         for i in ids], dtype=torch.float32)


def sample_weights(clipw, x):
    samples_per_clip = x[0].numel() // x.shape[-1]
    return (clipw / samples_per_clip).repeat_interleave(samples_per_clip)


def projection(x, w, n, seed):
    flat = x.reshape(-1, x.shape[-1])
    weight = sample_weights(w, x)
    mu = weight @ flat
    weighted = (flat - mu) * weight.sqrt().unsqueeze(1)
    torch.manual_seed(seed)
    _, sigma, v = torch.svd_lowrank(weighted, q=n + 4, niter=3)
    return {"mean": mu, "projection": v[:, :n] / sigma[:n].clamp_min(1e-5)}


def load_interval(a, b):
    xs, ys = [], []
    for i in range(len(records)):
        states = torch.load(OLD / "features" / f"{i:03}.pt", weights_only=True, mmap=True, map_location="cpu")
        assert states.shape == (25, 30, 21, 1024)
        xs.append(states[a].clone())
        ys.append(states[b + 1].clone())
    return torch.stack(xs), torch.stack(ys)


def fit_lowrank(phi, err, w):
    h = phi.reshape(-1, phi.shape[-1]).double()
    z = err.reshape(-1, err.shape[-1]).double()
    weight = sample_weights(w, phi).double()
    h = h * weight.sqrt().unsqueeze(1)
    z = z * weight.sqrt().unsqueeze(1)
    gram = h.T @ h
    reg = 1e-2 * gram.diag().mean()
    lhs = gram + torch.eye(gram.shape[0], dtype=gram.dtype) * reg
    rhs = h.T @ z
    chol = torch.linalg.cholesky(lhs)
    coef = torch.cholesky_solve(rhs, chol)
    reduced_predictor = chol.T @ coef
    _, _, vt = torch.linalg.svd(reduced_predictor, full_matrices=False)
    out = vt[:16]
    return (coef @ out.T).float(), out.float()


def moments(x, y, ids, sl):
    xt = x[ids, :, sl, :].reshape(-1, x.shape[-1])
    delta = y[ids, :, sl, :].reshape_as(xt) - xt
    weight = sample_weights(clip_weights(ids), x[ids, :, sl, :]).sqrt()
    xt = xt.double() * weight[:, None]
    delta = delta.double() * weight[:, None]
    return xt.T @ xt, xt.T @ delta, delta.square().sum()


def refit_base(x, y, train, val):
    slices = [slice(0, 5), slice(5, None)]
    train_parts = [moments(x, y, train, sl) for sl in slices]
    val_parts = [moments(x, y, val, sl) for sl in slices]
    def combine(parts):
        return tuple((5 * a + 576 * b) / 581 for a,b in zip(*parts))
    train_parts.append(combine(train_parts))
    val_parts.append(combine(val_parts))
    out = []
    for (g,c,_), (v,q,e) in zip(train_parts, val_parts):
        vals, u = torch.linalg.eigh(g)
        c = u.T @ c
        proj = u.T @ v @ u
        cross = u.T @ q
        low = []
        for lam in (1e-6, 1e-4, .001, .01, .1, 1.):
            mat = c / (vals + lam * g.diag().mean()).unsqueeze(1)
            loss = (e + (mat * (proj @ mat)).sum() - 2 * (mat * cross).sum()) / e
            low.append((float(loss), lam))
        chosen = min(low)[1]
        mat = c / (vals + chosen * g.diag().mean()).unsqueeze(1)
        out.append((torch.eye(len(vals),dtype=u.dtype) + u @ mat).float())
    return out[2], out[:2]


def fit(stage, x, y, ids, bases):
    w = clip_weights(ids)
    xfit = x[ids]
    f = frame_features(xfit, sampled=True)
    fproj = projection(f, w, 4, 132)
    code = coordinates(f, fproj).unsqueeze(-2)
    result = {"frame": fproj, "regions": []}
    static = []
    for i, sl in enumerate([slice(0, 5),slice(5, None)]):
        xi = xfit[:, :, sl]
        proj = projection(xi, w, 16, 21 + i)
        qi = coordinates(xi, proj)
        error = y[ids, :, sl] - xi @ bases[i]
        h, o = fit_lowrank(basis(qi, code), error, w)
        result["regions"].append({"base": bases[i], "token": proj, "head": h, "out": o})
        static.append(fit_lowrank(basis(qi, qi[..., :4]), error, w))
    return result, static


def clipmetrics(stage, a, b, x, y, ids, shared, trained, static):
    rows = []
    for i in ids:
        xi, yi = x[i], y[i]
        frame = frame_features(xi, sampled=True)
        code = coordinates(frame, trained["frame"]).unsqueeze(-2)
        for reg, sl in enumerate([slice(0,5), slice(5,None)]):
            inp, target = xi[:,sl], yi[:,sl]
            r = trained["regions"][reg]
            q = coordinates(inp, r["token"])
            pred = inp @ r["base"]
            h, o = static[reg]
            predictions = {
                "shared": inp @ shared,
                "typed": pred,
                "token_nonlinear": pred + (basis(q,q[...,:4]) @ h) @ o,
                "context": pred + (basis(q,code) @ r["head"]) @ r["out"],
                "wrong_frame_context": pred + (basis(q,torch.roll(code, len(code)//2, dims=0)) @ r["head"]) @ r["out"],
            }
            denom = (target - inp).square().mean().item()
            for arm, v in predictions.items():
                rows.append(dict(split=stage,interval=f"{a}-{b}", region=("special","patch")[reg],
                            arm=arm,i=i,domain=scenes[i][0],scene=scenes[i][1],
                            error=(target-v).square().mean().item(), update=denom))
    return rows


def summarize(rows):
    by_scene = collections.defaultdict(list)
    for r in rows:
        by_scene[(r["domain"],r["scene"])].append(r)
    domain_values = {}
    for domain in sorted({d for d,s in by_scene}):
        ns, ds = [], []
        for (d,s), items in by_scene.items():
            if d!=domain:
                continue
            ns.append(sum(r["error"] for r in items)/len(items)); ds.append(sum(r["update"] for r in items)/len(items))
        domain_values[domain] = (sum(ns)/len(ns),sum(ds)/len(ds))
    all_domain = sum(n for n,d in domain_values.values())/sum(d for n,d in domain_values.values())
    return {"domain_balanced":all_domain,**{k:n/d for k,(n,d) in domain_values.items()}}


def atomicjson(name, value):
    path = OUT / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n"); tmp.replace(path)


def write_scores(allrows):
    grouped=collections.defaultdict(list)
    for r in allrows:
        grouped[(r["split"],r["interval"],r["region"],r["arm"])].append(r)
    with (OUT/"feature_scores.csv").open("w") as f:
        cols=["split","interval","region","arm","domain_balanced",*domains]
        writer=csv.DictWriter(f,cols);writer.writeheader()
        for keys, rr in sorted(grouped.items()):
            writer.writerow({**dict(zip(cols,keys)), **summarize(rr)})
    with (OUT/"per_clip.csv").open("w") as f:
        writer=csv.DictWriter(f,list(allrows[0]));writer.writeheader();writer.writerows(allrows)


def parity(weights, x):
    # Feed 21 archived samples into their true 581-token positions; verify actual runtime applies
    # the same correction to those tokens for multiple frames simultaneously.
    pix = torch.linspace(5,580,16).long()
    sample = x[0,:8]
    dense = torch.zeros(1,len(sample),581,1024)
    dense[0,:,:5] = sample[:,:5]
    dense[0,:,pix] = sample[:,5:]
    out = apply_interval(dense, weights)[0]
    c = coordinates(frame_features(sample,True),weights["frame"]).unsqueeze(-2)
    expected=[]
    for i,sl in enumerate([slice(0,5),slice(5,None)]):
        inp=sample[:,sl]; r=weights["regions"][i]
        q=coordinates(inp,r["token"])
        expected.append(inp@r["base"] + (basis(q,c)@r["head"])@r["out"])
    expected=torch.cat(expected,dim=1)
    actual = torch.cat((out[:,:5],out[:,pix]),dim=1)
    torch.testing.assert_close(actual,expected,rtol=2e-4,atol=2e-4)
    return float((actual-expected).abs().max())


def main():
    torch.set_num_threads(2); torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
    prior, testing = split_sets()
    tr, val, nested, test = indices(prior),indices(ridge_hold),indices(prior-testing),indices(testing)
    atomicjson("splits.json",dict(original_train=sorted(prior),old_ridge_validation=sorted(ridge_hold),
                    refit_train=sorted(prior-testing),new_test=sorted(testing),
                    counts={"original_train":len(tr),"old_ridge_validation":len(val),"refit_train":len(nested),"new_test":len(test)}))
    allrows=[]
    deployed={}
    for split, train, check in (("archived_maps_old_ridge_val",tr,val),("refit_new_test",nested,test)):
        for a,b in INTERVALS:
            print(time.strftime("%H:%M:%S"),split,a,b,"load",flush=True)
            x,y=load_interval(a,b)
            if split=="refit_new_test":
                print(time.strftime("%H:%M:%S"),"fit fresh base",flush=True)
                shared,bases=refit_base(x,y,train,val)
            else:
                base=OLD/"maps"
                shared=torch.load(base / f"{a:02}_{b:02}_shared.pt",weights_only=True,map_location="cpu")[0]
                bases=torch.load(base / f"{a:02}_{b:02}_typed.pt",weights_only=True,map_location="cpu")
            result,static=fit(split,x,y,train,bases)
            allrows.extend(clipmetrics(split,a,b,x,y,check,shared,result,static))
            near=parity(result,x)
            print(time.strftime("%H:%M:%S"),"full runtime parity",near,flush=True)
            if split.startswith("archived"):deployed[f"{a}-{b}"]=result
            write_scores(allrows)
            del x,y,result,static
        if split.startswith("archived"):
            path=OUT/"maps.pt"; tmp=path.with_suffix(".tmp")
            torch.save({"intervals":deployed},tmp);tmp.replace(path)
            atomicjson("ready.json",{"path":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                                    "layout":[[6,6],[8,10]],"source":"original typed and low-rank correction on original fit scenes"})
        print(time.strftime("%H:%M:%S"),"completed",split,flush=True)
    atomicjson("complete.json",{"run":"complete","comparisons":len(allrows)})

if __name__=="__main__":
    main()
