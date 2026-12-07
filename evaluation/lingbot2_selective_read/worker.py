"""Inject the candidate at the model factory, then call the unmodified official benchmark worker."""
import argparse
from pathlib import Path
import sys

import lingbot_map2
from variant import CANDIDATES, install

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'evaluation/lingbot2_vs_abot_20261130'))
import infer


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--candidate', choices=CANDIDATES, required=True)
    args, remaining = parser.parse_known_args()
    original = lingbot_map2.load_model

    def load_model(*positional, **kwargs):
        return install(original(*positional, **kwargs), args.candidate)

    lingbot_map2.load_model = load_model
    sys.argv = ['infer.py', '--model', 'lingbot2', *remaining]
    infer.main()


if __name__ == '__main__':
    main()
