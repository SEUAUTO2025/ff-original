"""Real-RGB hybrid streaming smoke test, deliberately NOT a speed benchmark.

The frozen native model runs only at the protocol's committed keyframes. Every
other image runs its original DINO embedding and the trained scene reader,
without the teacher aggregator or prediction heads. No cached query features,
query teacher targets, or future-key outputs are read. Capture copies keyframe
features to CPU, so this instrumented path must not be used to report FPS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

try:
    from .model import HEIGHT, WIDTH, SceneReader
except ImportError:
    from model import HEIGHT, WIDTH, SceneReader


ROOT = Path(__file__).resolve().parents[2]


def memory_inputs(history, memory_keys):
    """Reproduce data.SceneDataset's past-key inputs, including FP16 depth.

    History items contain only actual committed-key outputs, never an ordinary
    query target. All geometry is computed on CPU like the offline dataset.
    """
    if not history or memory_keys < 1:
        raise ValueError("Need at least one committed key and positive memory_keys")
    selected = history[-memory_keys:]
    selected = [selected[0]] * (memory_keys - len(selected)) + selected
    anchor = selected[-1]
    anchor_depth = anchor["depth"].half().float()
    valid_anchor = torch.isfinite(anchor_depth) & (anchor_depth > 0)
    if not bool(valid_anchor.any()):
        raise ValueError(f"Key {anchor['frame_id']} has no positive finite depth")
    scale = anchor_depth[valid_anchor].median()
    anchor_pose = anchor["pose"].float()
    anchor_rotation_t = anchor_pose[:3, :3].T
    anchor_translation = anchor_pose[:3, 3]
    ys = torch.arange(18, dtype=torch.float32) * 16 + 7.5
    xs = torch.arange(32, dtype=torch.float32) * 16 + 7.5
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    uv1 = torch.stack((xx, yy, torch.ones_like(xx)), dim=-1).reshape(-1, 3)
    iy, ix = (yy + 0.5).long(), (xx + 0.5).long()
    xyz = torch.zeros(memory_keys, 581, 3)
    for slot, key in enumerate(selected):
        depth = key["depth"].half().float()[iy, ix].flatten()
        valid = torch.isfinite(depth) & (depth > 0)
        safe_depth = torch.where(valid, depth, torch.zeros_like(depth))
        rays = torch.linalg.solve(key["intrinsics"].float(), uv1.T).T
        local_xyz = rays * safe_depth[:, None]
        pose = key["pose"].float()
        world_xyz = local_xyz @ pose[:3, :3].T + pose[:3, 3]
        transformed = (world_xyz - anchor_translation) @ anchor_rotation_t.T / scale
        xyz[slot, 5:] = torch.where(valid[:, None], transformed, torch.zeros_like(transformed))
    return {
        "key_features": torch.stack([key["features"] for key in selected])[None],
        "memory_xyz": xyz[None],
        "anchor_depth": torch.where(valid_anchor, anchor_depth / scale, torch.zeros_like(anchor_depth))[None],
        "anchor_pose": anchor_pose,
        "scale": scale,
        "anchor_id": anchor["frame_id"],
        "memory_ids": [key["frame_id"] for key in selected],
    }


def decode_student(prediction, inputs):
    """Convert normalized reader predictions back into the native world gauge."""
    anchor = inputs["anchor_pose"]
    scale = inputs["scale"]
    relative_rotation = prediction["rotation"][0].detach().float().cpu()
    relative_translation = prediction["translation"][0].detach().float().cpu() * scale
    pose = torch.eye(4, dtype=torch.float32)
    pose[:3, :3] = anchor[:3, :3] @ relative_rotation
    pose[:3, 3] = anchor[:3, :3] @ relative_translation + anchor[:3, 3]
    packed_intrinsics = prediction["intrinsics"][0].detach().float().cpu()
    intrinsics = torch.eye(3, dtype=torch.float32)
    intrinsics[0, 0] = packed_intrinsics[0] * WIDTH
    intrinsics[1, 1] = packed_intrinsics[1] * HEIGHT
    intrinsics[0, 2] = packed_intrinsics[2] * WIDTH
    intrinsics[1, 2] = packed_intrinsics[3] * HEIGHT
    return {
        "pose": pose,
        "intrinsics": intrinsics,
        "depth": prediction["depth"][0].detach().float().cpu() * scale,
        "confidence": prediction["confidence"][0].detach().float().cpu(),
    }


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--scene", required=True, help="Exact validation scene ID in the collector protocol")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--limit", type=int, help="Optional prefix length; must retain at least eight frames")
    return parser.parse_args()


@torch.inference_mode()
def main(args=None):
    args = parse_args() if args is None else args
    protocol_bytes = args.protocol.read_bytes()
    protocol = json.loads(protocol_bytes)
    if protocol.get("schema_version") != 1 or protocol.get("prefix") != 8:
        raise ValueError("Expected collector schema 1 with an eight-frame initialization prefix")
    if protocol.get("resolution") != [HEIGHT, WIDTH]:
        raise ValueError("Live reader supports only native 288x512 images")
    scenes = [scene for scene in protocol["scenes"] if scene["scene"] == args.scene]
    if len(scenes) != 1 or scenes[0]["split"] != "validation":
        raise ValueError("--scene must identify exactly one validation scene in the protocol")
    scene = scenes[0]
    limit = len(scene["images"]) if args.limit is None else args.limit
    if not 8 <= limit <= len(scene["images"]):
        raise ValueError("--limit must be between 8 and the number of protocol images")
    images = scene["images"][:limit]
    if not all(Path(image).is_file() for image in images):
        raise FileNotFoundError("At least one protocol RGB image is missing")
    key_ids = [key for key in protocol["key_ids"] if key < limit]
    if key_ids != sorted(set(key_ids)) or key_ids[:8] != list(range(8)) or any(key < 0 for key in key_ids):
        raise ValueError("Protocol key_ids must be sorted and include the full initialization prefix")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Refusing to overwrite a nonempty live output directory")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    protocol_hash = hashlib.sha256(protocol_bytes).hexdigest()
    expected_protocol = config.get("cache_protocol_sha256")
    if expected_protocol is not None and expected_protocol != protocol_hash:
        raise ValueError("Live protocol hash differs from the training-cache protocol")
    if scene["scene"] not in config["validation_scenes"]:
        raise ValueError("Scene is not in the checkpoint's held-out validation set")
    memory_keys = int(config["memory_keys"])
    if memory_keys < 1:
        raise ValueError("Checkpoint has invalid memory_keys")
    if not torch.cuda.is_available():
        raise RuntimeError("The native LingBot streaming path requires CUDA")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    reader = SceneReader(**config["model"]).cuda().eval()
    reader.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint

    # Importing the collector supplies the exact native path and Capture hooks.
    try:
        from .collect import Capture, load_model
    except ImportError:
        from collect import Capture, load_model
    weights = ROOT / "weight/lingbot-map-v2-base-streaming"
    native = load_model(weights / "model_weights.pt", config=weights / "config.json", compile=False, depth=True)
    if (native.height, native.width) != (HEIGHT, WIDTH):
        raise ValueError("Native model geometry differs from the reader")
    capture = Capture(native)
    counts = {"native_frame_blocks": 0, "native_camera_head": 0, "native_depth_head": 0}
    def counter(name):
        def hook(*unused):
            counts[name] += 1
        return hook
    hooks = [block.register_forward_hook(counter("native_frame_blocks"))
             for block in native._native.aggregator.frame_blocks]
    hooks.extend([native._native.camera_head.register_forward_hook(counter("native_camera_head")),
                  native._native.depth_head.register_forward_hook(counter("native_depth_head"))])

    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "schema_version": 1, "status": "running", "scene": scene["scene"], "split": "validation",
        "visit_id": scene.get("visit_id"), "images": images, "frames_requested": limit,
        "key_ids": key_ids, "checkpoint": str(args.checkpoint.resolve()),
        "protocol": str(args.protocol.resolve()), "protocol_sha256": protocol_hash,
        "reader_config": config["model"], "memory_keys": memory_keys,
        "native_model": native.metadata, "native_compile": False,
        "source_sha256": {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                          for name in ("live.py", "model.py", "collect.py", "data.py")},
        "confidence_trained": False,
        "confidence_note": "Ordinary-frame student confidence is untrained and must not be used as a calibrated quality score; keyframes use native teacher confidence.",
        "purpose": "Real-RGB replacement-path feasibility only, not GT accuracy or a speed benchmark",
        "timing_scope": "No FPS reported. Eager native path, Capture CPU copies, output transfers, and potentially concurrent jobs invalidate speed conclusions.",
        "query_teacher_targets_read": False, "cached_query_features_read": False,
        "key_depth_for_memory": "FP16 round trip matching offline SceneDataset before median scale and patch unprojection",
        "prefix_emission": "Frames 0..7 are initialized jointly and emitted on arrival of frame 7",
        "memory_recompile_policy": "Only after an actual keyframe commit; anchor and last K keys then remain fixed for ordinary queries",
    }
    write_json(args.output / "metadata.json", metadata)
    history, outputs, routing = [], [], []
    compiled_memory, memory_data, anchor_depth = None, None, None
    compiler_calls = reader_calls = 0
    keys = set(key_ids)
    try:
        with native.create_stream(output_device="cuda") as stream:
            for frame_id, image in enumerate(images):
                if frame_id in keys:
                    capture.keep_taps = True
                    capture.taps = None
                    prediction = stream.online(image, persistent=True)
                    if prediction is None:
                        continue
                    poses = prediction["poses_c2w"].detach().reshape(-1, 4, 4).float().cpu()
                    intrinsics = prediction["intrinsics"].detach().reshape(-1, 3, 3).float().cpu()
                    depths = prediction["depth"].detach().reshape(-1, HEIGHT, WIDTH).float().cpu()
                    confidence = prediction["depth_conf"].detach().reshape(-1, HEIGHT, WIDTH).float().cpu()
                    emitted_ids = list(range(8)) if frame_id == 7 else [frame_id]
                    if len(poses) != len(emitted_ids) or capture.taps is None or len(capture.taps) != len(emitted_ids):
                        raise RuntimeError("Native prefix/keyframe outputs or captured taps have unexpected length")
                    for j, emitted_id in enumerate(emitted_ids):
                        output = dict(pose=poses[j], intrinsics=intrinsics[j], depth=depths[j], confidence=confidence[j])
                        outputs.append(output)
                        routing.append(dict(frame_id=emitted_id, route="native_key", anchor_id=emitted_id))
                        history.append(dict(frame_id=emitted_id, pose=poses[j], intrinsics=intrinsics[j],
                                            depth=depths[j].half(), features=capture.taps[j].clone()))
                    history = history[-memory_keys:]
                    memory_data = memory_inputs(history, memory_keys)
                    anchor_depth = memory_data["anchor_depth"].to(native.device)
                    if reader.memory_mode != "none":
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            compiled_memory = reader.compile_memory(
                                memory_data["key_features"].to(native.device),
                                memory_data["memory_xyz"].to(native.device),
                            )
                        compiler_calls += 1
                    del prediction
                else:
                    if not stream.ready or memory_data is None:
                        raise RuntimeError("An ordinary frame arrived before initialization")
                    if any(key >= frame_id for key in memory_data["memory_ids"]):
                        raise RuntimeError("Noncausal memory key selected")
                    capture.keep_taps = False
                    previous_counts = dict(counts)
                    previous_state = (stream._count, stream._paged.count, id(stream._camera))
                    pixels = native.prepare(image).detach().to(native.device, copy=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        # Bypass Capture.embed and every native frame/global/head
                        # block. This is the same pre-aggregator patch embedding
                        # that the collector quantized to BF16 for training.
                        tokens, _, _ = capture.original_embed(pixels, stream._count)
                        query = tokens[..., 5:, :].reshape(1, 576, 1024).to(torch.bfloat16)
                        prediction = reader(query, compiled_memory, anchor_depth=anchor_depth)
                    outputs.append(decode_student(prediction, memory_data))
                    reader_calls += 1
                    if previous_counts != counts or previous_state != (stream._count, stream._paged.count, id(stream._camera)):
                        raise RuntimeError("Ordinary student path called native blocks/heads or changed committed clock/camera ownership")
                    routing.append(dict(frame_id=frame_id, route="student_read", anchor_id=memory_data["anchor_id"],
                                        memory_ids=memory_data["memory_ids"]))
                    del prediction, tokens, query, pixels
                if frame_id % 16 == 15 or frame_id == limit - 1:
                    print(json.dumps({"scene": scene["scene"], "processed": frame_id + 1,
                                      "requested": limit, "reader_calls": reader_calls}), flush=True)
            metadata["final_committed_clock"] = stream._count
        if len(outputs) != limit or [row["frame_id"] for row in routing] != list(range(limit)):
            raise RuntimeError("Live outputs do not cover every input frame in order")
        arrays = {"poses_c2w": torch.stack([row["pose"] for row in outputs]).numpy(),
                  "intrinsics": torch.stack([row["intrinsics"] for row in outputs]).numpy(),
                  "depth": torch.stack([row["depth"] for row in outputs]).numpy(),
                  "confidence": torch.stack([row["confidence"] for row in outputs]).numpy(),
                  "frame_ids": np.arange(limit, dtype=np.int64),
                  "is_keyframe": np.array([i in keys for i in range(limit)], dtype=np.bool_),
                  "confidence_is_native": np.array([i in keys for i in range(limit)], dtype=np.bool_)}
        for name in ("poses_c2w", "intrinsics", "depth", "confidence"):
            if not np.isfinite(arrays[name]).all():
                raise RuntimeError(f"Nonfinite live output: {name}")
        if not (arrays["depth"] > 0).all():
            raise RuntimeError("Nonpositive live depth")
        temporary = args.output / "predictions.npz.tmp"
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        temporary.replace(args.output / "predictions.npz")
        metadata.update(status="complete", frames=limit, reader_calls=reader_calls,
                        compiler_calls=compiler_calls, native_forward_counts=counts,
                        ordinary_native_blocks_and_heads_skipped=True, routing=routing,
                        outputs="predictions.npz")
        write_json(args.output / "metadata.json", metadata)
    except Exception as exc:
        metadata.update(status="failed", frames_emitted=len(outputs), error=f"{type(exc).__name__}: {exc}",
                        reader_calls=reader_calls, compiler_calls=compiler_calls, native_forward_counts=counts)
        write_json(args.output / "metadata.json", metadata)
        raise
    finally:
        for hook in hooks:
            hook.remove()
        capture.close()


if __name__ == "__main__":
    main()
