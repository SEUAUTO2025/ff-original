"""Score each completed arm of a native-resolution stage intervention."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"evaluation/lingbot2_target_speed"), str(ROOT/"evaluation/lingbot2_vs_abot_20261130")]
import score_clip


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for path in sorted(args.output.glob("*/meta.json")):
        folder = path.parent
        if (folder/"quality.json").exists():
            continue
        meta = json.loads(path.read_text())
        # data/{dataset}/{scene}/manifest.json
        score_clip.BASE = Path(meta["manifest"]).parents[3]
        result = score_clip.score(folder)
        print(meta["policy"], result["pose"], flush=True)


if __name__ == "__main__":
    main()
