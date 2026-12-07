"""Capture native, conditional and approximate layer-16 endpoints on paired read-only frames."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs/lingbot2_training_free/manifest.json"
DEST = ROOT / "outputs/lingbot_spatial_recompute/closed_loop_calibration"
ORDER = ("arkitscenes", "tartanair", "waymo")
QUOTAS = dict(arkitscenes=10, tartanair=4, waymo=10)
SCHEMA = {
    "x_student": "fp16[N,77,1024], layer 12 input after approximate gap 5..10",
    "x_native": "fp16[N,77,1024], layer 12 input after exact gap 5..10",
    "x_anchor": "fp16[N,77,1024], same positions in layer 12 input at latest exact committed key",
    "y_native": "fp16[N,77,1024], layer 16 output after both exact gaps",
    "y_cond": "fp16[N,77,1024], exact 12..16 output on student's layer 12 input",
    "y_approx": "fp16[N,77,1024], cheap layer 16 output on student's layer 12 input",
    "y_anchor": "fp16[N,77,1024], same positions in layer 16 output at latest exact committed key",
    "shared_delta": "fp32[N,96], layer 12 x_student minus x_anchor, before training row sampling, concatenate camera ::32, registers ::32 averaged, all 576 patches ::32 averaged",
    "first_local_delta": "fp16[N,77,256], layer 5 input minus latest key layer 5 input, local ::4 channels",
    "first_shared_delta": "fp32[N,96], same full-grid shared design as shared_delta, at layer 5",
    "frame_id": "int32[N], numeric source filename index within original trajectory",
    "key_id": "int32[N], latest exact committed source frame before this read",
    "age": "int32[N], frame_id minus key_id", "commit_count": "int32[N], number of full committed frames before this read",
    "token_ids": "int16[N,77], indices in original grid including 5 leading special tokens",
    "patch_ids": "int16[N,72], zero-based indices in 18x32 image patch grid, identical to token_ids[:,5:]-5",
    "pred_native_c2w": "fp32[N,4,4], paired full-model camera pose",
    "pred_approx_c2w": "fp32[N,4,4], paired two-gap cheap output pose",
}


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def source_id(path):
    return int(Path(path).name.split("_",1)[0])


def clip_plan(rows, split, hold, length, stride):
    # Use only original calibration windows; recover past RGB on the identical sensor/trajectory.
    options = []
    files = None
    for r in rows:
        imgs = r["images"][:length]
        ids = list(map(source_id, imgs))
        if len(imgs) != length or ids != list(range(ids[0], ids[0]+length)):
            raise ValueError(f"Non-contiguous calibration window {r['scene']}")
        first = Path(imgs[0])
        if files is None:
            suffix = first.name.split("_", 1)[1]
            files = {source_id(p):str(p) for p in first.parent.glob(f"*_{suffix}")}
        if not all(files.get(i)==v for i,v in zip(ids, imgs)):
            raise ValueError(f"RGB target references mismatch {r['scene']}")
        start = ids[0]
        avail = 0
        while avail < 128 and start-1-avail in files:
            avail += 1
        warm = 128 if avail == 128 else 64 if avail >= 64 else avail
        if warm >= 8:
            options.append((warm, r, ids))
    if not options:
        raise ValueError(f"No RGB prefix for {rows[0]['scene']}")
    warm, r, ids = max(options,key=lambda item:item[0])
    ds, scene, start = r["dataset"], r["scene"], ids[0]
    warm_begin = start-warm
    # Initial eight source frames form the joint prefix. Remaining commit phase is
    # fixed in absolute source time to match uniform_keyframe_ids(..., interval=stride).
    all_ids = list(range(warm_begin,ids[-1]+1))
    commits = [i for i in all_ids if i < warm_begin+8 or (i >= 8 and (i-8)%stride==0)]
    expected = [i for i in ids if i not in commits]
    if not expected:
        raise ValueError("No read-only measurements")
    record = dict(dataset=ds,scene=scene,split=split,source_split=r.get("source_split",r["split"]),
                  prior_base_fit=(ds,scene) not in hold,source_manifest_index=r["_idx"],
                  warmup_start=warm_begin,warmup_frames=warm,frame_ids=ids,commit_ids=commits,
                  read_ids=expected,camera=r.get("camera"),environment=r.get("environment"),
                  path=f"{split}/{ds}/{scene}.npz")
    return record, {i:files[i] for i in all_ids}


def make_manifest(source, length, stride):
    old = json.loads(source.read_text())
    forbidden = {(x["dataset"],x["scene"]) for k in ("screen","development","long_validation") for x in old[k]}
    hold = set(map(tuple,old["ridge_holdout_scenes"]))
    scenes = {}
    for idx,r in enumerate(old["calibration"]):
        key = r["dataset"],r["scene"]
        if r["split"]!="calibration" or (r["dataset"]=="waymo" and r["source_split"]!="train"):
            raise ValueError(f"Invalid calibration record {idx}")
        if key in forbidden:
            raise ValueError(f"Scene overlaps external validation: {key}")
        scenes.setdefault(key,[]).append(dict(r,_idx=idx))
    by_dataset = {}
    paths = {}
    for ds in ORDER:
        candidates = [key for key in scenes if key[0]==ds]
        if ds=="tartanair":
            # Two independent TartanAir trajectories in a single unused environment.
            valid = [key for key in candidates if scenes[key][0]["environment"]=="seasonsforest"][:2]
        else:
            valid = [key for key in candidates if key in hold][:2]
        if len(valid)!=2:
            raise ValueError(f"Missing held-out {ds} sources")
        train = [key for key in candidates if key not in valid][:QUOTAS[ds]]
        if len(train)!=QUOTAS[ds]:
            raise ValueError(f"Missing training {ds} sources")
        by_dataset[ds] = {}
        for split, keys in (("train",train),("check",valid)):
            by_dataset[ds][split] = []
            for key in keys:
                record, paths[key] = clip_plan(scenes[key],split,hold,length,stride)
                by_dataset[ds][split].append(record)
    items = []
    for i in range(max(QUOTAS.values())):
        for split in ("train","check"):
            for ds in ORDER:
                if i < len(by_dataset[ds][split]):
                    items.append(by_dataset[ds][split][i])
    spec=dict(version=1,resolution=[512,288],source_manifest=str(source.resolve()),length=length,
              prefix=8, key_interval=stride, gap_layers_inclusive=[[5,10],[12,16]],
              protocol="Original calibration target windows only, native RGB and frozen camera/transformer. Prefix eight exact, then original uniform commit function with explicit interval four by default to exercise a read-only history on short training sequences. Both ordinary branches rollback. Targets use the same native committed history, with no GT/input from KITTI, VBR, or 7Scenes.",
              spatial_sampling="5 special tokens and 72 stratified patches. One per 2x4 cell (9x8 cells). Per-frame deterministic independent cell offsets; all paired tensors use the same rows.",
              shape_note="N counts read-only frames in the 30-frame default clip. Each .npz is written atomically, independent of collection ordering.",
              schema=SCHEMA,clips=items)
    return spec, paths


def sampled_rows(frame_id, scene_seed):
    cells = np.arange(576).reshape(9,2,8,4).transpose(0,2,1,3).reshape(72,8)
    rng=np.random.default_rng(np.random.SeedSequence([12335,scene_seed,frame_id]))
    ids=cells[np.arange(len(cells)),rng.integers(8,size=len(cells))]
    return np.r_[np.arange(5),ids+5].astype(np.int16)


def save_shard(path, collected):
    data={name:np.stack([r[name] for r in collected]) for name in SCHEMA}
    n=len(collected)
    for k, v in data.items():
        if not np.isfinite(v).all():
            raise RuntimeError(f"Nonfinite {k} in {path}")
        if k.startswith(("x_","y_")) and v.shape!=(n,77,1024):
            raise ValueError((k,v.shape))
    np.testing.assert_array_equal(data["frame_id"]-data["key_id"],data["age"])
    np.testing.assert_array_equal(data["token_ids"][:,5:]-5,data["patch_ids"])
    if (data["age"]<=0).any() or np.any(np.diff(data["frame_id"])<=0):
        raise ValueError("Invalid native read-only clock")
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as fp:
        np.savez(fp,**data)
    os.replace(tmp,path)


def do_collect(spec, files, output, todo, eager):
    import torch
    from probe import ConditionalIntervention, differential, load_model

    def shared(compact):
        # Input is ::4 compressed, matching the existing 256+96-dimensional online design.
        return torch.cat((compact[...,0,::8],compact[...,1:5,::8].mean(-2),
                          compact[...,5:,::8].mean(-2)),-1).reshape(96).cpu().numpy()

    class Capture:
        def __init__(self, stream):
            self.base=stream.stage_transfer
            self.cond=ConditionalIntervention(stream,self.base,["all_tokens"])
            self.skipped=self.base.skipped
            self.anchor_x=self.anchor_y=None
            self.rec=None

        def begin(self, layer, x):
            self.base.begin(layer,x)
            if layer==12:
                self.anchor_x=x[:,-1:].detach().clone()

        def finish(self, layer, y):
            self.base.finish(layer,y)
            if layer==16:
                self.anchor_y=y[:,-1:].detach().clone()

        def sample(self, value):
            return value[0,0].index_select(0,self.rows).to(torch.float16).cpu().numpy()

        def predict(self, layer, x):
            if layer not in self.base.starts:
                return x
            if self.native:
                y=self.cond.exact(layer,x)
                if layer==12:
                    self.rec["x_native"]=self.sample(x)
                    self.rec["y_native"]=self.sample(y)
                return y
            approx=self.base.predict(layer,x)
            compact=x[...,::4].float()-self.base.anchors[layer][0]
            if layer==5:
                self.rec["first_local_delta"]=self.sample(compact)
                self.rec["first_shared_delta"]=shared(compact)
            else:
                cond=self.cond.exact(layer,x)
                self.rec["x_student"]=self.sample(x)
                self.rec["x_anchor"]=self.sample(self.anchor_x)
                self.rec["y_anchor"]=self.sample(self.anchor_y)
                self.rec["shared_delta"]=shared(compact)
                self.rec["y_approx"]=self.sample(approx)
                self.rec["y_cond"]=self.sample(cond)
            return approx

    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    wd=ROOT/"weight/lingbot-map-v2-base-streaming"
    model=load_model(wd/"model_weights.pt", config=wd/"config.json",compile=not eager,depth=True)
    if (model.width,model.height)!=(512,288):
        raise RuntimeError("Only native 512×288 allowed")
    differential.install(model,"temporal_two_512")
    import zlib
    with torch.inference_mode():
        for q in todo:
            scene=q["dataset"],q["scene"]
            clocks=set(q["commit_ids"])
            sampled=set(q["read_ids"])
            seed=zlib.crc32(("/".join(scene)).encode())
            collected=[]; last_commit=None
            start=time.monotonic()
            with model.create_stream(output_device="cuda") as stream:
                cap=Capture(stream)
                stream.stage_transfer=cap
                for fid,p in sorted(files[scene].items()):
                    if fid not in clocks and fid not in sampled:
                        continue
                    f=model.prepare(p).to(model.device)
                    if fid in clocks:
                        stream.online(f,persistent=True)
                        last_commit=fid
                        continue
                    n=stream._count
                    ids=sampled_rows(fid,seed)
                    cap.rows=torch.from_numpy(ids.astype(np.int64)).to(model.device)
                    cap.rec=dict(frame_id=np.int32(fid),key_id=np.int32(last_commit),age=np.int32(fid-last_commit),
                                 commit_count=np.int32(n),token_ids=ids,patch_ids=(ids[5:]-5).astype(np.int16))
                    for cap.native, label in ((True,"native"),(False,"approx")):
                        pred=stream.online(f,persistent=False)
                        cap.rec[f"pred_{label}_c2w"]=pred["poses_c2w"].reshape(4,4).float().cpu().numpy().copy()
                        if stream._count!=n:
                            raise RuntimeError("Read-only branch changed the committed history")
                    if set(cap.rec)!=set(SCHEMA):
                        raise RuntimeError(f"Missing fields {set(SCHEMA)-set(cap.rec)}")
                    collected.append(cap.rec)
            if [int(v["frame_id"]) for v in collected]!=q["read_ids"]:
                raise RuntimeError("Collected wrong read frames")
            path=output/q["path"]
            save_shard(path,collected)
            print(f"{q['split']} {'/'.join(scene)}: {len(collected)} reads, {q['warmup_frames']} warm, {time.monotonic()-start:.1f}s, {path.stat().st_size/(1<<20):.1f}MiB",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=SOURCE)
    p.add_argument("--output",type=Path,default=DEST)
    p.add_argument("--length",type=int,default=30)
    p.add_argument("--stride",type=int,default=4)
    p.add_argument("--limit",type=int,help="Maximum number of selected clips to visit including already-complete clips")
    p.add_argument("--dataset",choices=ORDER)
    p.add_argument("--split",choices=("train","check"))
    p.add_argument("--eager",action="store_true")
    p.add_argument("--plan",action="store_true",help="Resolve scenes, frame paths and shapes on CPU; write output index and stop")
    args=p.parse_args()
    if not 4<=args.length<=30 or not 2<=args.stride<=16 or (args.limit is not None and args.limit<1):
        p.error("length in [4,30], stride in [2,16], limit positive")
    spec, files=make_manifest(args.source,args.length,args.stride)
    spec["compile"]=not args.eager
    args.output.mkdir(exist_ok=True,parents=True)
    index=args.output/"manifest.json"
    if index.exists() and json.loads(index.read_text())!=spec:
        raise ValueError("Existing calibration configuration differs; choose a distinct output directory")
    if not index.exists():
        atomic_json(index,spec)
    todo=[q for q in spec["clips"] if (args.dataset is None or q["dataset"]==args.dataset) and
          (args.split is None or q["split"]==args.split)][:args.limit]
    sizes=Counter((q["split"],q["dataset"]) for q in todo)
    print(f"{len(todo)} clips, {sum(len(q['read_ids']) for q in todo)} read frames, {dict(sizes)}; {index}",flush=True)
    todo=[q for q in todo if not (args.output/q["path"]).is_file()]
    if not args.plan and todo:
        do_collect(spec,files,args.output,todo,args.eager)


if __name__=="__main__":
    main()
