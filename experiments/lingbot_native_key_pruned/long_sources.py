"""Frozen, full external calibration trajectories for the long-clip branch."""
import bisect
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARKIT = ROOT / "datasets/arkitscenes_calibration/prepared_pruning/Training"
TARTAN = ROOT / "datasets/tartanair_calibration/prepared/calibration"
SEQUENCES = (
    TARTAN / "office/Easy/P001", ARKIT / "42445806", ARKIT / "47332400",
    TARTAN / "office/Easy/P004", ARKIT / "42897455", ARKIT / "41048251",
)


def load_records(short_records):
    """Use the complete ordered RGB list from each original sequence manifest."""
    records, sources = [], []
    short = {(r["dataset"], r["scene"]) for r in short_records}
    visits = set()
    for sequence in SEQUENCES:
        path = sequence / "sequence.json"
        raw = path.read_bytes()
        data = json.loads(raw)
        scene = data["scene"].replace("/", "_")
        images = data["images"]
        if (data["split"] != "calibration" or (data["dataset"], scene) in short or
                len(images) != data["frames"] or len(images) <= 320 or len(set(images)) != len(images)):
            raise ValueError(f"Invalid or overlapping long calibration sequence: {path}")
        if not all(Path(p).is_file() for p in images):
            raise FileNotFoundError(f"Missing calibration RGB frame in {sequence}")
        if data["dataset"] == "arkitscenes":
            if data["visit_id"] in visits:
                raise ValueError(f"Repeated ARKit training visit: {data['visit_id']}")
            visits.add(data["visit_id"])
            clock = data["timestamps"]
        else:
            clock = data["frame_ids"]
        if len(clock) != len(images) or any(b <= a for a,b in zip(clock, clock[1:])):
            raise ValueError(f"Non-monotonic sequence clock: {path}")
        records.append(dict(dataset=data["dataset"], scene=scene, frames=len(images), images=images))
        sources.append(dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest()))
    return records, sources


def long_targets(count, keys):
    """32 deterministic quantiles of actual ordinary arrivals over the whole trajectory."""
    key_set = set(keys)
    ordinary = [i for i in range(count) if i not in key_set]
    if len(ordinary) < 32:
        raise ValueError("Long calibration needs 32 distinct ordinary arrivals")
    return [ordinary[(i * (len(ordinary) - 1) + 15) // 31] for i in range(32)]


def read_cost(plan):
    keys, targets = plan["key_ids"], plan["target_ids"]
    native_keys = bisect.bisect_left(keys, targets[-1])
    warm = sum(bisect.bisect_left(keys, i) >= 72 for i in targets)
    return dict(scene=plan["scene"], full_frames=plan["frames"], selected_keys=len(keys),
                committed_before_last_target=native_keys, ordinary_probe_forwards=2 * len(targets),
                targets_with_full_history=warm)
