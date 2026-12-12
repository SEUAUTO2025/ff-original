"""Run the native pipeline with independent depth and pose decoder settings."""
import argparse
import json
from pathlib import Path

import torch

from .run import run


def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/a8.json"))
    cli.add_argument("--size", choices=["l", "b", "s"], required=True)
    for side in ("depth", "pose"):
        cli.add_argument("--" + side, choices=["native", "w8a16", "w8a8", "w6a6", "w4a4"], default="native")
        cli.add_argument("--" + side + "-options", type=json.loads, default={})
        cli.add_argument("--" + side + "-package", type=Path,
                         help="Load a decoder-only .pt in place of on-the-fly PTQ")
    cli.add_argument("--memory-fraction", type=float)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--sequences", nargs="+")
    cli.add_argument("--max-frames", type=int)
    return cli


def configure(args):
    config = json.loads(args.config.read_text(encoding="utf8"))
    key = "depthpro2_" + args.size
    config["models"] = {key: config["models"][key]}
    for name, target in (("depth", config["models"][key]), ("pose", config["pose_fallback"])):
        mode = getattr(args, name)
        opts = getattr(args, name + "_options")
        packet = getattr(args, name + "_package")
        if not isinstance(opts, dict) or "mode" in opts or "package_path" in opts:
            raise ValueError(f"Unexpected {name} options: {opts}")
        target.pop("quantization", None)
        if packet:
            if mode != "native" or set(opts) - {"graph"}:
                raise ValueError("Only graph can be overridden for a decoder package")
            rec = torch.load(packet, map_location="meta", weights_only=True)
            expected = key if name == "depth" else "vggtmu"
            if rec["model"] != expected:
                raise ValueError(f"Expected {expected}, got {rec['model']}")
            target["quantization"] = dict(rec["options"], package_path=str(packet.resolve()), **opts)
        elif mode != "native":
            target["quantization"] = dict(mode=mode, **opts)
        elif opts:
            raise ValueError(f"Native {name} does not accept PTQ options")
    if args.memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    return config, key


def main():
    args = arguments().parse_args()
    config, key = configure(args)
    return run(config, key, args.output, args.output.name, args.sequences, args.max_frames)


if __name__ == "__main__":
    raise SystemExit(main())
