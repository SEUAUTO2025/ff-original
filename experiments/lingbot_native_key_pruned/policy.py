"""Persistent frame schedules for the matched LingBot KITTI experiments."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "baseline/lingbot-map-v2"))
from lingbot_map2.utils.load_fn import exact_keyframe_ids, quarter_keyframe_ids, uniform_keyframe_ids

CAPS = {"cap25": (1, 4), "cap33": (1, 3), "cap50": (1, 2), "cap75": (3, 4)}
POLICIES = ("legacy", "quarter", *CAPS)


def select_keys(count, policy):
    """Return raw input IDs; cap policies may only remove keys from legacy Uniform320."""
    if policy == "quarter":
        return quarter_keyframe_ids(count)
    legacy = uniform_keyframe_ids(count, prefix=8)
    if policy == "legacy":
        return legacy
    if policy not in CAPS:
        raise ValueError(f"Unknown keyframe policy {policy!r}; choose from {POLICIES}")
    numerator, denominator = CAPS[policy]
    limit = 8 if count < 32 else min(320, count * numerator // denominator)
    if len(legacy) <= limit:
        return legacy
    positions = exact_keyframe_ids(len(legacy), prefix=8, num_keyframes=limit)
    return [legacy[index] for index in positions]


def result_policy_name(policy):
    # Preserve metadata identity for existing exact-quarter outputs.
    return "quarter_uniform" if policy == "quarter" else policy


def result_directory(root, policy):
    """Keep existing exact-quarter files and segregate all other schedules."""
    return root if policy == "quarter" else root / "policies" / policy
