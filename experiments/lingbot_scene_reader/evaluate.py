"""Evaluate teacher agreement, never label it ground-truth accuracy or FPS."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

try:
    from .data import SceneDataset, collate_samples, to_device
    from .model import SceneReader
except ImportError:
    from data import SceneDataset, collate_samples, to_device
    from model import SceneReader


def rotation_degrees(prediction, target):
    """SO(3) angle using atan2, stable at identical rotations and near pi."""
    relative = prediction.float().transpose(-1, -2) @ target.float()
    skew = torch.stack((relative[..., 2, 1] - relative[..., 1, 2],
                        relative[..., 0, 2] - relative[..., 2, 0],
                        relative[..., 1, 0] - relative[..., 0, 1]), dim=-1)
    sin = torch.linalg.vector_norm(skew, dim=-1) / 2
    cos = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    return torch.rad2deg(torch.atan2(sin, cos))


def metric_rows(prediction, batch, control):
    rows = []
    rot = rotation_degrees(prediction["rotation"], batch["target_rotation"])
    translation = torch.linalg.vector_norm(prediction["translation"].float() - batch["target_translation"], dim=-1)
    for i, scene in enumerate(batch["scene"]):
        depth = prediction["depth"][i].float()
        target = batch["target_depth"][i]
        teacher_valid = batch["target_valid"][i]
        predicted_valid = torch.isfinite(depth) & (depth > 0)
        valid = teacher_valid & predicted_valid
        absrel = float(((depth[valid] - target[valid]).abs() / target[valid]).mean()) if bool(valid.any()) else None
        row = {
            "scene": scene, "query_id": int(batch["query_id"][i]), "anchor_id": int(batch["anchor_id"][i]),
            "control": control, "depth_teacher_absrel": absrel,
            "rotation_teacher_deg": float(rot[i]) if torch.isfinite(rot[i]) else None,
            "translation_teacher_anchor_scale_l2": float(translation[i]) if torch.isfinite(translation[i]) else None,
            "full_pixel_prediction_valid_fraction": float(predicted_valid.float().mean()),
            "full_pixel_teacher_valid_fraction": float(teacher_valid.float().mean()),
            "teacher_valid_pixel_coverage": float(valid.sum() / teacher_valid.sum()) if bool(teacher_valid.any()) else None,
        }
        if "intrinsics" in prediction:
            error = (prediction["intrinsics"][i].float() - batch["target_intrinsics"][i]).abs().mean()
            row["intrinsics_teacher_normalized_l1"] = float(error) if torch.isfinite(error) else None
        rows.append(row)
    return rows


def aggregate(rows):
    metrics = sorted(set().union(*(set(row) for row in rows)) - {"scene", "query_id", "anchor_id", "control"}) if rows else []
    result = {"frames": len(rows)}
    for name in metrics:
        values = [row[name] for row in rows if row.get(name) is not None]
        result[name] = sum(values) / len(values) if values else None
    return result


@torch.inference_mode()
def evaluate_model(model, dataset, *, device="cpu", batch_size=2, controls=True):
    model.eval()
    device = torch.device(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_samples)
    rows = []
    wrong_available = len(dataset.scene_first_sample) > 1
    for cpu_batch in loader:
        batch = to_device(cpu_batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            memory = model.compile_memory(batch["key_features"], batch["memory_xyz"])
            prediction = model(batch["query_features"], memory, anchor_depth=batch["anchor_depth"])
        rows.extend(metric_rows(prediction, batch, "student"))
        identity = {
            "depth": batch["anchor_depth"],
            "rotation": torch.eye(3, device=device).expand(len(batch["scene"]), 3, 3),
            "translation": torch.zeros(len(batch["scene"]), 3, device=device),
        }
        rows.extend(metric_rows(identity, batch, "anchor_identity"))
        if controls:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                no_memory = model(batch["query_features"], None, anchor_depth=None)
            rows.extend(metric_rows(no_memory, batch, "no_memory_at_test"))
            if wrong_available:
                # Different-scene donor chosen before looking at predictions.
                # Keep the actual query and target. This is intentionally a
                # mismatched-memory diagnostic, not a deployable baseline.
                donors = [dataset[dataset.wrong_history_index(scene)] for scene in batch["scene"]]
                wrong = to_device(collate_samples(donors), device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    wrong_memory = model.compile_memory(wrong["key_features"], wrong["memory_xyz"])
                    wrong_prediction = model(batch["query_features"], wrong_memory, anchor_depth=batch["anchor_depth"])
                rows.extend(metric_rows(wrong_prediction, batch, "wrong_scene_history"))
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["control"], row["scene"])].append(row)
    per_scene = [{"control": control, "scene": scene, **aggregate(group)}
                 for (control, scene), group in sorted(grouped.items())]
    summary = {}
    for control in sorted({r["control"] for r in rows}):
        scene_rows = [r for r in per_scene if r["control"] == control]
        metrics = [key for key in scene_rows[0] if key not in {"control", "scene", "frames"}]
        average = {"scenes": len(scene_rows), "frames": sum(r["frames"] for r in scene_rows)}
        for metric in metrics:
            values = [r[metric] for r in scene_rows if r.get(metric) is not None]
            average[metric] = sum(values) / len(values) if values else None
        summary[control] = average
    return {
        "scope": "Teacher-relative agreement on cached inputs; NOT ground-truth accuracy and NOT end-to-end latency",
        "split": dataset.split, "aggregation": "Equal-weight mean of per-scene frame means",
        "coordinate_system": "Current camera to latest past keyframe camera; translation/depth normalized by that keyframe's median depth",
        "anchor_identity": "Previous keyframe depth copied on the same pixel grid; identity relative pose; no warp",
        "no_memory_at_test": "Ablation of the trained reader; not an independently trained no-memory baseline",
        "wrong_history": "Different-scene key features and geometry in donor anchor coordinates" if wrong_available else "Unavailable: only one scene",
        "confidence": "Not trained or calibrated in this pilot; not used to filter metrics",
        "summary": summary, "per_scene": per_scene, "per_frame": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--memory-keys", type=int, default=None)
    parser.add_argument("--memory-mode", choices=("multi", "last", "none"), default=None,
                        help="Must match checkpoint architecture; use --no-controls to omit test-time controls")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--no-controls", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if args.memory_mode is not None and args.memory_mode != config["model"]["memory_mode"]:
        raise ValueError("--memory-mode must match the trained checkpoint; controls already include no-memory evaluation")
    model = SceneReader(**config["model"]).to(args.device)
    model.load_state_dict(checkpoint["model"], strict=True)
    dataset = SceneDataset(args.data_dir, "validation", args.memory_keys or config["memory_keys"])
    if set(dataset.scenes) & set(config["train_scenes"]):
        raise ValueError("Evaluation scenes overlap checkpoint training scenes")
    report = evaluate_model(model, dataset, device=args.device, batch_size=args.batch_size, controls=not args.no_controls)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
