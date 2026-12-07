"""Measure the marginal effect of the output-side cache on an unchanged query schedule."""
import json

import numpy as np

from score_common import OUT, load_gt, read, score

rows = []
for scene, start in [("pumpkin_seq-07", 16), ("fire_seq-03", 144), ("chess_seq-03", 0)]:
    folder = OUT / "ling" / f"{scene}_{start}"
    memory_path = folder / "quarter_memory.npz"
    if not memory_path.exists():
        continue
    gt = load_gt(scene, start)
    memory = read(memory_path)
    plain = read(folder / "quarter_guided.npz")
    full = read(folder / "full.npz")
    sc = score(memory_path, full, gt, scene, start)["metric_scale"]
    added = memory["memory"]
    np.testing.assert_array_equal(memory["ids"], gt["ids"])
    np.testing.assert_array_equal(memory["roi"], plain["roi"])
    np.testing.assert_array_equal(memory["repair"], plain["repair"])
    np.testing.assert_array_equal(memory["pose"], plain["pose"])
    np.testing.assert_array_equal(memory["K"], plain["K"])
    np.testing.assert_array_equal(memory["z"][~added], plain["z"][~added])
    np.testing.assert_array_equal(memory["conf"][~added], plain["conf"][~added])
    assert (plain["conf"][added] == 0).all() and not (added & plain["repair"]).any()
    assert not added[~plain["tracked"]].any()
    data = {"scene": scene, "frames_written": int(added.any(axis=(1, 2)).sum())}
    rows.append(data)
    correct = abs(memory["z"] * sc - gt["depth"]) <= .05
    for label, value in [("new", 2), ("seen", 1)]:
        eligible = (gt["mask"] == value) & ~gt["key"][:, None, None] & (gt["depth"] > 0)
        newly_covered = eligible & added
        hits = int((correct & newly_covered).sum())
        n = int(newly_covered.sum())
        data[label] = dict(rays=int(eligible.sum()), added_support=n, added_5cm=hits,
                           fraction_correct_when_added=hits / n if n else None,
                           marginal_5cm_gain_pp=100 * hits / eligible.sum())
dest = OUT / "ling/memory_effect.json"
dest.write_text(json.dumps(rows, indent=2))
for row in rows:
    print(row["scene"], row["frames_written"], row["new"])
