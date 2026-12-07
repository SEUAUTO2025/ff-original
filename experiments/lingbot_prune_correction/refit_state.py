"""Refit only the second shared map against real student inputs under paired histories."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "outputs/lingbot2_training_free"
OUT = ROOT / "outputs/lingbot_prune_correction/state_refit"


def stable_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def freeze():
    source = json.loads((OLD / "manifest.json").read_text())
    excluded = set(map(tuple, source["ridge_holdout_scenes"]))
    for group in ("screen", "development", "long_validation"):
        excluded.update((r["dataset"], r["scene"]) for r in source[group])
    full = {}
    for r in source["calibration"]:
        k = (r["dataset"], r["scene"])
        if k in full or k in excluded:
            continue
        home = Path(r["images"][0]).parent
        pattern = "*_" + str(r["camera"]) + ".jpg" if k[0] == "waymo" else "*_rgb.png"
        paths = sorted(home.glob(pattern))
        # Long indoor clips have dense positions even after quality-based preprocessing.
        # Only use uninterrupted ordinal runs (the filename prefixes, not the filesystem order).
        runs = []
        previous = None
        for p in paths:
            raw = int(p.stem.split("_")[0])
            if previous is None or raw != previous + 1:
                runs.append([])
            runs[-1].append(p)
            previous = raw
        if not runs:
            continue
        images = max(runs, key=len)
        target_length = 160 if k[0] == "waymo" else 272
        if len(images) < target_length:
            continue
        first = (len(images) - target_length) // 2
        full[k] = [str(x) for x in images[first:first + target_length]]
    records = []
    for ds in ("waymo", "arkitscenes", "tartanair"):
        candidates = sorted([k for k in full if k[0] == ds],
                            key=lambda k:stable_hash("second-shared-v1/" + "/".join(k)))
        if len(candidates) < 2:
            raise ValueError(f"Fewer than two eligible scenes for {ds}")
        for k in candidates[:2]:
            images = full[k]
            # Four blocks of eight neighbouring late arrivals: identical GT-free targets
            # in both arms and a 1:3 write/read mix under the sparse schedule.
            starts = [4 * round(x / 4) for x in np.linspace(len(images)/2, len(images)-8, 4)]
            ids = [j for base in starts for j in range(base, base+8)]
            assert len(set(ids)) == 32 and max(ids) < len(images)
            records.append(dict(dataset=ds, scene=k[1], frames=len(images), images=images, target=ids))
    cfg = dict(version="state-refit-v1", records=records, schedules={"dense":1, "sparse":4},
               ridge=.03, patch_samples=64, weighting="equal scene; native token frequencies 5:576",
               first_map="06_06_shared.pt", second_prior="08_10_shared.pt",
               student_input_after_stage=7, teacher_target_after_stage=10, skip_physical=[13,14,17,18,19,20,21,22],
               note="All scans use only two training scenes/domain; date/GT/evaluation outcomes not used for fit. "
               "Dense and sparse collect native teacher exits and first-gap-corrected student inputs under matched "
               "histories within each arm, using identical current images in the two arms. "
               "Sparse uses an imposed interval 4, not the target dataset's exact schedule.")
    dest = OUT / "protocol.json"
    OUT.mkdir(exist_ok=True,parents=True)
    if dest.exists():
        assert cfg == json.loads(dest.read_text()), "Frozen plan does not match current inputs"
    else:
        tmp=dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(cfg,indent=2)+"\n")
        tmp.replace(dest)
    return cfg


def atomic_tensor(path, value):
    import torch
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    torch.save(value,tmp)
    tmp.replace(path)


def atomic_json(path, value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2)+"\n")
    tmp.replace(path)


def replay(model, cfg, rec, step, images, student):
    import torch
    from campaign_stream import PrunedStream
    from lingbot_map2.utils.load_fn import uniform_keyframe_ids
    wanted=set(rec["target"])
    keys=set(uniform_keyframe_ids(rec["frames"],prefix=8,interval=step))
    # Skipping non-target read-only arrivals leaves the clock, paged KV, camera state unchanged.
    samples={}
    model.pruning_skip=(6,) if student else ()
    model.pruning_maps={6:[torch.load(OLD/"maps"/cfg["first_map"],weights_only=True)[0].cuda()]} if student else {}
    target_state=8 if student else 11
    indices=torch.cat([torch.arange(5),torch.linspace(5,580,cfg["patch_samples"]).long()]).cuda()
    def keep(layer, tok):
        if layer==target_state:
            assert tok.shape==(1,1,581,1024)
            samples[current]=tok[0,0].index_select(0,indices).detach().float().cpu()
    st=PrunedStream(model,output_device="cuda")
    model._stream=st
    try:
        for current in range(len(images)):
            if current not in keys and current not in wanted:
                continue
            model.pruning_capture=keep if current in wanted else None
            st.online(images[current],persistent=current in keys)
    finally:
        st.close()
        model.pruning_capture=None
    assert set(samples)==wanted
    return torch.stack([samples[k] for k in rec["target"]])


def fit_map(cfg, tensors):
    import torch
    base=torch.load(OLD/"maps"/cfg["second_prior"],weights_only=True)[0].double()
    gram=torch.zeros_like(base)
    rhs=torch.zeros_like(base)
    for x,y in tensors:
        for region,weight in ((slice(0,5),5/581),(slice(5,None),576/581)):
            xx=x[:,region].reshape(-1,1024).double()
            yy=y[:,region].reshape(-1,1024).double()
            w=weight/(len(tensors)*len(xx))
            gram.addmm_(xx.T,xx,alpha=w)
            rhs.addmm_(xx.T,yy-xx@base,alpha=w)
    lam=cfg["ridge"]*gram.trace()/len(gram)
    result=(base+torch.linalg.solve(gram+lam*torch.eye(len(gram),dtype=gram.dtype),rhs)).float().contiguous()
    assert torch.isfinite(result).all() and result.shape==base.shape
    return [result]


def validate_updates():
    """Measure each incremental fit on held-back trajectories under both write schedules."""
    import torch
    torch.set_num_threads(4)
    cfg = freeze()
    base = torch.load(OLD / "maps" / cfg["second_prior"], weights_only=True)[0]
    samples = {name:[torch.load(OUT / "samples" / f"{name}_{i}.pt", weights_only=True)
                     for i in range(len(cfg["records"]))] for name in cfg["schedules"]}
    report = []
    for i, rec in enumerate(cfg["records"]):
        weights = {"old":base}
        for name, pairs in samples.items():
            weights[name] = fit_map(cfg,[p for j,p in enumerate(pairs) if j != i])[0]
        for history, pairs in samples.items():
            x, y = pairs[i]
            row = {"scene":rec["scene"],"dataset":rec["dataset"],"history":history}
            for label, ids in (("special",slice(0,5)),("patch",slice(5,None))):
                xx, yy = x[:,ids], y[:,ids]
                denominator=(yy-xx).square().mean().item()
                row[label+"_target_energy"]=denominator
                for name, matrix in weights.items():
                    row[label+"_"+name]=(xx@matrix-yy).square().mean().item()/denominator
            for name in weights:
                numerator = 5 * row["special_target_energy"] * row["special_"+name]
                numerator += 576 * row["patch_target_energy"] * row["patch_"+name]
                denominator = 5 * row["special_target_energy"] + 576 * row["patch_target_energy"]
                row["all_"+name] = numerator / denominator
            report.append(row)
    summary={}
    for history in samples:
        subset=[r for r in report if r['history']==history]
        summary[history]={k:float(np.mean([r[k] for r in subset])) for k in subset[0]
                          if k.split('_')[0] in ('all','patch','special') and not k.endswith('energy')}
    atomic_json(OUT/"loo_diagnostics.json",dict(rows=report,mean_scene=summary,
        protocol="Leave one scene out of the state update; old shared prior may have seen other excerpts from the same scenes. Mean-scene squared feature error relative to teacher-stage update energy in native token proportions. No geometric GT or model selection."))
    print(json.dumps(summary,indent=2),flush=True)


def run():
    cfg=freeze()
    import torch
    sys.path.insert(0,str(ROOT/"acc-research/experiments/lingbot2_training_free"))
    from lingbot_map2 import load_model
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    weights=ROOT/"weight/lingbot-map-v2-base-streaming"
    model=load_model(weights/"model_weights.pt",config=weights/"config.json",device="cuda",depth=False,compile=False)
    for name,step in cfg["schedules"].items():
        fits=[]
        for i,rec in enumerate(cfg["records"]):
            cache=OUT/"samples"/f"{name}_{i}.pt"
            if not cache.exists():
                with torch.inference_mode():
                    # Preprocess each input once for both teacher and pruned replay.
                    images=[]
                    for a in range(0,len(rec["images"]),16):
                        images.extend(model.prepare(rec["images"][a:a+16])[0].unbind(0))
                    y=replay(model,cfg,rec,step,images,False)
                    x=replay(model,cfg,rec,step,images,True)
                    atomic_tensor(cache,(x,y))
                    del images,y,x
            fits.append(torch.load(cache,weights_only=True,map_location="cpu"))
            print(name,i+1,len(cfg["records"]),rec["scene"],flush=True)
        result=fit_map(cfg,fits)
        atomic_tensor(OUT/f"{name}.pt",result)
        print(name,"matrix ready",flush=True)
    atomic_json(OUT/"ready.json",dict(maps=["dense.pt","sparse.pt"],scenes=len(cfg["records"]),target_frames=192))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--freeze",action="store_true")
    ap.add_argument("--validate",action="store_true")
    args=ap.parse_args()
    if args.freeze:
        print([(r["dataset"],r["scene"],r["frames"]) for r in freeze()["records"]])
    elif args.validate:
        validate_updates()
    else:
        run()
