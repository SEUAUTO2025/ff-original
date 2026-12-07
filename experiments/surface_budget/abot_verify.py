"""Paired checks for identical budgets, state isolation and incremental geometry from carrying a patch."""

import json
from pathlib import Path

import numpy as np

from score_common import OUT, load_gt, open_sequence, read


def errors(a, b):
    return float(np.max(np.abs(a.astype(np.float64) - b), initial=0.0))


def verify(folder):
    scene, start = folder.name.rsplit("_", 1)
    gt = load_gt(scene, int(start))
    full, match, border, guide = [
        read(folder / (name + ".npz"))
        for name in ("full", "matching", "quarter_border", "quarter_guided")
    ]
    calls = guide["roi"].any((1, 2))
    np.testing.assert_array_equal(calls, border["roi"].any((1, 2)))
    np.testing.assert_array_equal(guide["pose"], match["pose"])
    np.testing.assert_array_equal(guide["tracked"], match["tracked"])
    np.testing.assert_array_equal(
        guide["z"][~guide["repair"]], match["z"][~guide["repair"]]
    )
    data = dict(
        clip=folder.name,
        crop_frames=guide["ids"][calls].tolist(),
        full_frames=guide["ids"][~guide["tracked"]].tolist(),
        quarter_controls_budget_and_trace_agree=True,
    )
    if not (folder / "quarter_memory.npz").exists():
        return data
    memory = read(folder / "quarter_memory.npz")
    for field in (
        "ids",
        "pose",
        "tracked",
        "key",
        "roi",
        "repair",
        "warm_pose",
        "warm_z",
    ):
        np.testing.assert_array_equal(guide[field], memory[field])
    carried = memory["memory"]
    np.testing.assert_array_equal(guide["z"][~carried], memory["z"][~carried])
    np.testing.assert_array_equal(guide["conf"][~carried], memory["conf"][~carried])
    assert not np.any(carried & (guide["repair"] | (guide["conf"] > 0)))
    assert not carried[~guide["tracked"]].any()
    assert (memory["conf"][carried] > 0).all()
    seq = open_sequence("7scenes/" + scene)
    warm_gt = seq.frame(int(full["warm_id"])).depth[4::8, 4::8]
    warm_pred = full["warm_z"]
    valid_warm = (warm_gt > 0) & (warm_pred > 0)
    scale = np.median(warm_gt[valid_warm] / warm_pred[valid_warm])
    np.testing.assert_array_equal(memory["ids"], gt["ids"])
    new = (gt["mask"] == 2) & (gt["depth"] > 0) & ~memory["key"][:, None, None]
    v = carried & new
    good = np.abs(scale * memory["z"] - gt["depth"]) <= 0.05
    data.update(
        memory_and_guided_frames_crops_poses_exact=True,
        persisted_rays=int(carried.sum()),
        persisted_new_gt=int(v.sum()),
        persisted_new_correct_5cm=int((v & good).sum()),
        persisted_new_precision_5cm_pct=float(100 * (v & good).sum() / max(1, v.sum())),
        persisted_frame_count=int(carried.any((1, 2)).sum()),
        added_points_pct_of_all_new=float(100 * (v & good).sum() / max(1, new.sum())),
        unchanged_outside_carried=True,
    )
    if (folder / "quarter_border_memory.npz").exists():
        border_memory = read(folder / "quarter_border_memory.npz")
        for field in ("ids", "pose", "tracked", "key", "repair", "roi"):
            np.testing.assert_array_equal(border[field], border_memory[field])
        carried_border = border_memory["memory"]
        np.testing.assert_array_equal(
            border_memory["z"][~carried_border], border["z"][~carried_border]
        )
        assert not (carried_border & (border["conf"] > 0)).any()
        data["border_memory_same_quarter_budget_and_only_raw_holes"] = True
    if (folder / "key4.npz").exists():
        key4 = read(folder / "key4.npz")
        relj = key4["ids"] - int(start)
        np.testing.assert_array_equal(key4["key"], guide["key"])
        np.testing.assert_array_equal(
            key4["native_key"], (relj < 8) | ((relj - 7) % 4 == 0)
        )
        assert (
            not (key4["native_key"] & key4["tracked"]).any() and not key4["roi"].any()
        )
        data["key4_writes_scored"] = int((~key4["tracked"]).sum())
        data["key4_scheduled_scored"] = int(key4["native_key"].sum())
        data["key4_reference_writes_scored"] = int((~guide["tracked"]).sum())
    return data


if __name__ == "__main__":
    base = OUT / "abot"
    rows = [
        verify(d) for d in sorted(base.iterdir()) if (d / "quarter_guided.npz").exists()
    ]
    path = base / "quarter_checks.json"
    path.write_text(json.dumps(rows, indent=2))
    print(path.read_text())
