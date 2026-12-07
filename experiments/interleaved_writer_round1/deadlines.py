"""Raw-frame difference between first future neural read and next persistent write."""

from pathlib import Path
import json, csv, numpy as np

root = Path(__file__).resolve().parents[2]
out = root / "outputs/write_value_round1"
rows = []
for path in sorted((out / "bracket").glob("*/*/nospatial_events.json")):
    if path.parent.parent.name == "paired":
        continue
    with np.load(path.parent / "nospatial.npz") as data:
        actions = data["actions"]
    triplets = []
    for t, b in json.loads(path.read_text())["events"]:
        j = next(
            (
                i
                for i in range(t + 1, b + 1)
                if actions[i] in ("write", "refresh", "fallback", "failed_cheap_native")
            ),
            None,
        )
        if j is not None:
            triplets.append([t, b, j])
    if not triplets:
        continue
    times = np.array(triplets)
    lag = times[:, 1] - times[:, 2]
    rows.append(
        dict(
            split=path.parent.parent.name,
            sequence=path.parent.name,
            events=len(lag),
            early_transient=int((lag > 0).sum()),
            mean_lag=lag.mean(),
            mean_to_first_read=np.mean(times[:, 2] - times[:, 0]),
            mean_to_commit=np.mean(times[:, 1] - times[:, 0]),
        )
    )
with (out / "interleaved/reader_deadlines.csv").open("w") as f:
    w = csv.DictWriter(f, rows[0])
    w.writeheader()
    w.writerows(rows)
