from pathlib import Path
import csv, json

root = Path(__file__).resolve().parents[2]
main = root / "outputs/write_value_round1/interleaved"
out = root / "outputs/write_value_round1/first_reader_bands"
data = list(csv.DictReader((main / "native_matched_residual.csv").open()))
found = []
for seq in sorted(set(r["sequence"] for r in data if r["split"] == "test")):
    rows = {
        r["policy"]: r
        for r in data
        if r["split"] == "test" and r["sequence"] == seq and r["role"] == "first_R_after_T"
    }
    if not {"first_true_all", "oracle_all"} <= set(rows):
        continue
    after = rows["oracle_all"]
    early = rows["first_true_all"]
    if int(after["frames"]) < 2:
        continue
    ratios = [float(early[k]) / max(float(after[k]), 1e-8) for k in ["depth_pct", "position_m"]]
    found.append(
        dict(
            seq=seq,
            late_depth=float(after["depth_pct"]),
            late_position=float(after["position_m"]),
            ratios=ratios,
            supports=float(after["depth_pct"]) > 0.02 and max(ratios) < 0.8,
        )
    )
passed = sum(r["supports"] for r in found) >= 2
(out / "trigger.json").write_text(json.dumps(dict(passed=passed, rows=found), indent=2))
if not passed:
    (out / "not_triggered").touch()
print("RUN" if passed else "STOP")
