"""Train the causal scene reader; validate once after the final update.

Example: python train.py --data-dir /path/to/cache --output /path/to/new/run
All quality metrics compare to cached teacher outputs, not sensor ground truth.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

try:
    from .data import SceneDataset, collate_samples, to_device
    from .model import SceneReader
except ImportError:
    from data import SceneDataset, collate_samples, to_device
    from model import SceneReader


def masked_mean(value, mask):
    if not bool(mask.any()):
        return value.sum() * 0
    return value[mask].mean()


def training_losses(prediction, batch):
    valid = batch["target_valid"]
    log_prediction = prediction["depth"].float().clamp_min(1.e-5).log()
    log_target = batch["target_depth"].float().clamp_min(1.e-5).log()
    log_error = log_prediction - log_target
    depth_loss = masked_mean(log_error.abs(), valid)
    gradient_loss = (
        masked_mean((log_error[:, 1:] - log_error[:, :-1]).abs(), valid[:, 1:] & valid[:, :-1])
        + masked_mean((log_error[:, :, 1:] - log_error[:, :, :-1]).abs(), valid[:, :, 1:] & valid[:, :, :-1])
    )
    # Chordal SO(3) loss avoids the acos derivative singularity at identity.
    rotation_loss = (prediction["rotation"].float() - batch["target_rotation"]).square().sum((-1, -2)).mean() / 2
    translation_loss = F.smooth_l1_loss(prediction["translation"].float(), batch["target_translation"], beta=.05)
    intrinsics_loss = F.smooth_l1_loss(prediction["intrinsics"].float(), batch["target_intrinsics"], beta=.05)
    total = depth_loss + .5 * gradient_loss + rotation_loss + translation_loss + intrinsics_loss
    return {"total": total, "depth_log_l1": depth_loss, "depth_log_gradient": gradient_loss,
            "rotation_chordal": rotation_loss, "translation_smooth_l1": translation_loss,
            "intrinsics_smooth_l1": intrinsics_loss}


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--memory-keys", type=int, default=2)
    parser.add_argument("--memory-mode", choices=("multi", "last", "none"), default="multi")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=3.e-4)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def main(args=None):
    args = parse_args() if args is None else args
    if args.steps < 1 or args.batch_size < 1:
        raise ValueError("steps and batch-size must be positive")
    if (args.output / "checkpoint.pt").exists():
        raise FileExistsError(f"Refusing to overwrite {args.output / 'checkpoint.pt'}")
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    train_data = SceneDataset(args.data_dir, "train", args.memory_keys)
    validation_data = SceneDataset(args.data_dir, "validation", args.memory_keys)
    if set(train_data.scenes) & set(validation_data.scenes):
        raise ValueError("Training and validation scenes overlap")
    config = {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()}
    source_root = Path(__file__).resolve().parent
    source_hashes = {
        name: hashlib.sha256((source_root / name).read_bytes()).hexdigest()
        for name in ("data.py", "train.py", "evaluate.py", "model.py", "collect.py", "contract.md")
        if (source_root / name).is_file()
    }
    protocol_path = args.data_dir / "protocol.json"
    protocol_hash = hashlib.sha256(protocol_path.read_bytes()).hexdigest() if protocol_path.is_file() else None
    config.update(
        model={"width": args.width, "layers": args.layers, "heads": 4, "memory_mode": args.memory_mode},
        train_scenes=train_data.scenes, validation_scenes=validation_data.scenes,
        train_samples=len(train_data), validation_samples=len(validation_data),
        validation_policy="Exactly once after the final optimizer step; no checkpoint selection",
        supervision="Cached teacher outputs only; not ground-truth accuracy",
        confidence_trained=False,
        source_sha256=source_hashes,
        cache_protocol_sha256=protocol_hash,
        cache_protocol_path=str(protocol_path) if protocol_path.is_file() else None,
        cache_manifest=[{"path": str(record["path"]), "scene": record["scene"],
                         "visit_id": record["visit_id"], "bytes": record["path"].stat().st_size}
                        for record in train_data.records + validation_data.records],
        timing_scope="No end-to-end acceleration claim; encoder features and keyframe taps are cached",
    )
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "config.json", config)
    model = SceneReader(**config["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=0,
                        generator=generator, collate_fn=collate_samples)
    iterator = iter(loader)
    history = []
    model.train()
    for step in range(1, args.steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        batch = to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        # Compile memory within the gradient tape: its learned projection is
        # part of the student and must receive train-scene gradients.
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            memory = None if args.memory_mode == "none" else model.compile_memory(batch["key_features"], batch["memory_xyz"])
            prediction = model(batch["query_features"], memory, anchor_depth=batch["anchor_depth"])
            losses = training_losses(prediction, batch)
        if not torch.isfinite(losses["total"]):
            raise FloatingPointError(f"Nonfinite training loss at step {step}")
        losses["total"].backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError(f"Nonfinite gradients at step {step}")
        optimizer.step()
        row = {"step": step, **{name: float(value.detach()) for name, value in losses.items()},
               "gradient_norm": float(gradient_norm)}
        history.append(row)
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(json.dumps(row), flush=True)
            write_json(args.output / "history.json", history)
    # Save the final state before observing validation; no best-checkpoint logic.
    temporary = args.output / "checkpoint.pt.tmp"
    torch.save({"schema_version": 1, "model": model.state_dict(), "config": config,
                "step": args.steps, "optimizer": optimizer.state_dict()}, temporary)
    temporary.replace(args.output / "checkpoint.pt")
    try:
        from .evaluate import evaluate_model
    except ImportError:
        from evaluate import evaluate_model
    report = evaluate_model(model, validation_data, device=device, batch_size=args.batch_size)
    write_json(args.output / "validation.json", report)
    print(json.dumps({"checkpoint": str(args.output / "checkpoint.pt"), "validation": report["summary"]}), flush=True)
    return report


if __name__ == "__main__":
    main()
