"""Separate additional full calls from their effect on later matched outputs, using original key8 GT labels."""

import json

import numpy as np

from score_common import OUT, load_gt, open_sequence, read


def run(folder):
    scene, start = folder.name.rsplit("_", 1)
    oracle = load_gt(scene, int(start))
    full, regular, extra = [
        read(folder / f"{mode}.npz") for mode in ("full", "quarter_memory", "key4")
    ]
    sensor = (
        open_sequence("7scenes/" + scene).frame(int(full["warm_id"])).depth[4::8, 4::8]
    )
    val = (sensor > 0) & (full["warm_z"] > 0)
    scale = float(np.median(sensor[val] / full["warm_z"][val]))
    visible = (oracle["depth"] > 0) & (oracle["mask"] == 2)
    raw_ordinary = ~oracle["key"]
    rows = [
        dict(
            clip=folder.name,
            frames=int(part.sum()),
            rays=int(vis.sum()),
            stratum=code,
            quarter_memory_5cm=float(
                100
                * np.sum(
                    vis
                    & (regular["conf"] > 0)
                    & (np.abs(scale * regular["z"] - oracle["depth"]) <= 0.05)
                )
                / vis.sum()
            ),
            key4_5cm=float(
                100
                * np.sum(
                    vis
                    & (extra["conf"] > 0)
                    & (np.abs(scale * extra["z"] - oracle["depth"]) <= 0.05)
                )
                / vis.sum()
            ),
        )
        for code, part in [
            ("extra_full", raw_ordinary & ~extra["tracked"]),
            ("both_tracked", raw_ordinary & extra["tracked"] & regular["tracked"]),
            ("all_other_than_extra_full", raw_ordinary & extra["tracked"]),
        ]
        for vis in [visible & part[:, None, None]]
    ]
    return rows


if __name__ == "__main__":
    out = OUT / "abot"
    result = [
        record
        for folder in sorted(out.iterdir())
        if (folder / "key4.npz").exists()
        for record in run(folder)
    ]
    p = out / "key4_strata.json"
    p.write_text(json.dumps(result, indent=2))
    for row in result:
        print(row)
