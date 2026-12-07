"""Run native or pruned KITTI inference with the shared quarter-budget schedule."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from lingbot_map2.utils.cli import main as infer

from worker import BASE, OUT, WEIGHTS, install_method, read


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, choices=[f"{n:02d}" for n in range(11)])
    parser.add_argument("--method", choices=["native", "b14", "hybrid"], default="hybrid")
    parser.add_argument("--output-root", type=Path, default=OUT / "quarter")
    args = parser.parse_args(argv)
    manifest = read(BASE / "data/kitti" / args.scene / "manifest.json")
    images = manifest["images"]
    if len(images) != manifest["frames"]:
        raise ValueError("Input frame count disagrees with KITTI manifest")

    def setup(model):
        if args.method != "native":
            install_method(model, args.method)
        model.metadata.update(method=args.method, dataset="kitti", scene=args.scene,
                              frame_list_sha256=manifest["frame_list_sha256"])

    # Use the exact archived input order for each method. infer expects a JSON path list.
    with TemporaryDirectory() as directory:
        image_list = Path(directory) / "images.json"
        image_list.write_text(json.dumps(images))
        infer(["--checkpoint", str(WEIGHTS / "model_weights.pt"),
               "--config", str(WEIGHTS / "config.json"),
               "--image-list", str(image_list),
               "--output", str(args.output_root / args.method / args.scene)],
              model_setup=setup)


if __name__ == "__main__":
    main()
