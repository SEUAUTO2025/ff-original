"""Collect a common teacher target and strictly preceding committed frame features."""
import argparse
import bisect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/lingbot_prune_streaming/history/calibration"
PREVIOUS = ROOT / "outputs/lingbot_prune_correction/state_refit/protocol.json"
sys.path.insert(0, str(ROOT / "acc-research/experiments/lingbot2_training_free"))


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def protocol():
    from lingbot_map2.utils.load_fn import uniform_keyframe_ids

    original = json.loads(PREVIOUS.read_text())
    confirm = json.loads((ROOT / "outputs/lingbot_prune_correction/stream/protocol.json").read_text())
    banned = {(r["dataset"], r["scene"]) for r in confirm["cases"]}
    result = []
    for r in original["records"]:
        assert (r["dataset"], r["scene"]) not in banned
        commits = list(map(int, uniform_keyframe_ids(r["frames"], prefix=8, interval=4)))
        targets = r["target"]
        samples = set(targets)
        for current in targets:
            before = bisect.bisect_left(commits, current)
            assert before >= 2
            samples.update(commits[before - 2:before])
        assert min(samples) >= 8 and len(targets) == 32
        result.append(dict(r, fit_target=targets, target=sorted(samples), committed_ids=commits))
    data = dict(stage_input=5, stage_output=11, schedules={"sparse":4},
                regularization_prior="05_10_shared.pt", records=result,
                sampling="Five special tokens and 64 linearly spaced patch tokens from [5,580]. "
                         "Teacher input immediately before physical block 11, teacher exit after block 22. "
                         "Only fit_target is used for loss; target includes previous two committed supports.")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "protocol.json"
    if path.exists():
        assert json.loads(path.read_text()) == data
    else:
        save_json(path, data)
    return data


def collect(model, r):
    import torch
    from campaign_stream import PrunedStream

    indices = torch.cat((torch.arange(5), torch.linspace(5, 580, 64).long())).to(model.device)
    features = {5:{}, 11:{}}
    wanted = set(r["target"])
    keys = set(r["committed_ids"])
    frames = sorted(k for k in keys | wanted if k <= max(wanted))

    def record(boundary, tokens):
        if boundary in features:
            assert tokens.shape == (1, 1, 581, 1024)
            features[boundary][current] = tokens[0, 0].index_select(0, indices).detach().float().cpu()

    stream = PrunedStream(model, output_device="cuda")
    model._stream = stream
    try:
        with torch.inference_mode():
            for current in frames:
                model.pruning_capture = record if current in wanted else None
                stream.online(r["images"][current], persistent=current in keys)
    finally:
        model.pruning_capture = None
        stream.close()
    tensors = []
    for boundary in (5, 11):
        assert features[boundary].keys() == wanted
        tensor = torch.stack([features[boundary][k] for k in r["target"]])
        assert torch.isfinite(tensor).all()
        tensors.append(tensor)
    return tuple(tensors)


def main():
    import torch
    from lingbot_map2 import load_model

    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    config = protocol()
    if args.freeze:
        print([(r["scene"], len(r["target"])) for r in config["records"]])
        return
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    weights = ROOT / "weight/lingbot-map-v2-base-streaming"
    model = load_model(weights / "model_weights.pt", config=weights / "config.json",
                       device="cuda", depth=False, compile=False)
    for i, r in enumerate(config["records"]):
        p = OUT / f"sparse_{i}.pt"
        if not p.exists():
            pair = collect(model, r)
            temp = p.with_suffix(".tmp")
            torch.save(pair, temp)
            temp.replace(p)
        pair = torch.load(p, weights_only=True, map_location="cpu")
        assert all(t.shape == (len(r["target"]), 69, 1024) and torch.isfinite(t).all() for t in pair)
        print(i, r["scene"], pair[0].shape, flush=True)
    save_json(OUT / "ready.json", {"scenes":len(config["records"]), "targets":sum(len(r["fit_target"]) for r in config["records"])})


if __name__ == "__main__":
    main()
