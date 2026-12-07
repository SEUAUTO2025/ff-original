"""Freeze the dense B14 prefix, fit a replacement final gap and evaluate KITTI."""
from pathlib import Path
import argparse
import torch
import calibrate_state as cal
import run as evaluator
from layout import ROOT, candidate, read, save

parser = argparse.ArgumentParser()
parser.add_argument("--stage", type=int, choices=(13, 14, 15, 21), default=15)
stage = parser.parse_args().stage
out = ROOT / ("outputs/lingbot_b16_relocation" if stage == 15 else f"outputs/lingbot_b16_relocation_stage{stage}")
archive = ROOT / "outputs/lingbot2_pruning_limit_resume"
prefix = read(archive / "state_calibration/dense/b14_ready.json")
cuts = prefix["cuts"] + [[stage, stage]]
variant = candidate(16, cuts, "typed", "rollout_dense_v1")

def main():
    out.mkdir(exist_ok=True)
    folder = out / "calibration"
    folder.mkdir(exist_ok=True)
    maps = [Path(p) for p in prefix["maps"]]
    assert [cal.sha(p) for p in maps] == prefix["sha256"]
    cfg = cal.protocol(folder, {16: cuts})
    target = folder / f"stage{stage}.pt"
    prior = cal.ensure_prior([stage, stage])
    if not target.exists():
        from lingbot_map2 import load_model
        torch.set_num_threads(4)
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        weights = ROOT / "weight/lingbot-map-v2-base-streaming"
        model = load_model(weights/"model_weights.pt",config=weights/"config.json",device="cuda",compile=False,depth=False)
        teacher = cal.ensure_scenes(model,cfg,folder,"dense",[],[],[stage+1])
        student = cal.ensure_scenes(model,cfg,folder,"dense",prefix["cuts"],maps,[stage])
        pairs = ((cal.load_scene(x,s)[stage],cal.load_scene(y,t)[stage+1]) for (x,s),(y,t) in zip(student,teacher,strict=True))
        cal.atomic_tensor(target,cal.fit_typed(pairs,cal.typed(prior),cfg["ridge"]))
        del model
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    spec = dict(variant,maps=list(map(str,maps+[target])))
    save(out/"specs"/(variant["id"]+".json"),spec)
    evaluator.OUT = out
    rows = {}
    for r in evaluator.records:
        rows["original",r["scene"]] = dict(candidate="original",blocks=0,scene=r["scene"],frames=r["frames"],**evaluator.stats(evaluator.BASE/"results/kitti"/r["scene"]/"lingbot2",r))
    evaluator.measure(variant,rows,read(archive/"baseline.json"),{})
    evaluator.status("complete",candidate=variant["id"])
if __name__=="__main__":
    main()
