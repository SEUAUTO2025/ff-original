"""Score the next Key4 view on GT-only rays. Run from any directory; CSV goes to stdout.

Each room uses its archived trajectory and frames 0..95. Frames 0..7 initialize
the reference set, then 11, 15, ... are keyframes. Only ordinary frames after
frame 15 are scored. Visibility uses the existing registered RGB-D protocol.
The same physical surface can contribute multiple rays.
"""
import csv
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "experiments" / "surface_budget"))
from geometry_labels import X, Y, open_sequence, visibility


def counts_for_room(room):
    sequence = open_sequence("7scenes/" + room)
    frames = [sequence.frame(i) for i in range(96)]
    inverse_poses = [np.linalg.inv(frame.c2w) for frame in frames]
    references = []
    counts = np.zeros(5, dtype=np.int64)
    scored_frames = 0
    uv = np.stack([X, Y, np.ones_like(X)], axis=-1)
    for i, frame in enumerate(frames):
        if i < 8 or (i - 7) % 4 == 0:
            references.append(i)
            continue
        if i < 16:
            continue
        next_key = references[-1] + 4
        assert i < next_key < len(frames)
        depth = frame.depth[Y, X]
        valid_depth = depth > 0
        points = (uv @ np.linalg.inv(frame.K).T) * depth[..., None]
        novel = valid_depth.copy()
        for ref in references:
            _, off, occluded = visibility(
                points, novel, frames[ref].K, inverse_poses[ref] @ frame.c2w, frames[ref].depth)
            novel &= off | occluded
        seen, off, occluded = visibility(
            points, novel, frames[next_key].K, inverse_poses[next_key] @ frame.c2w, frames[next_key].depth)
        missed = off | occluded
        assert not (seen & missed).any()
        counts += [valid_depth.sum(), novel.sum(), seen.sum(), missed.sum(), (novel & ~(seen | missed)).sum()]
        scored_frames += 1
    assert scored_frames == 60 and counts[1] == counts[2:].sum() and counts[0] >= counts[1]
    return counts


if __name__ == "__main__":
    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(["room", "valid_depth_rays", "new_rays", "next_key_visible", "next_key_outside_or_occluded",
                     "next_key_ambiguous"])
    for name in ["chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs"]:
        output.writerow([name, *counts_for_room(name)])
        sys.stdout.flush()
