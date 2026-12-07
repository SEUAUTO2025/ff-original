"""Predeclared A8 rule for exact causal branch replay; run from anywhere."""
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[2] / "experiments/adaptive_refresh_restart"))
from score_swaps import Bank, Route, METRICS, group_mean, save_rows


def adaptive(bank, coverage, counts):
    actions = np.full(bank.n, "match", dtype="<U10")
    ages = np.zeros(bank.n, dtype=int)
    pre = ages.copy()
    anchor = 0
    actions[0] = "start"
    for i in range(1, bank.n):
        age = i - anchor
        pre[i] = age
        refresh = age >= 10
        if not bank.commit[i] and 7 <= age < 10:
            prev = i - 1
            assert ages[prev] == age - 1 and np.all(ages[anchor+1:i] > 0)
            support = counts[prev, age-1, 2] / max(1, counts[anchor+1, 1, 0])
            visible = coverage[prev, age-1]
            if age == 7:
                refresh = visible < .90 or support < .50
            else:
                refresh = visible < .95 or support < .75
        if bank.commit[i]:
            actions[i] = "commit"
        elif refresh:
            actions[i] = "active"
        else:
            assert bank.attempted[i, age]
            if bank.ok[i, age]:
                ages[i] = age
                continue
            actions[i] = "fallback"
        anchor = i
    return Route(actions, ages, pre)


def main():
    rows = []
    for file in sorted((OUT.parent / "banks").glob("*.npz")):
        b = Bank(file)
        baseline = b.route(8)
        b.fit_baseline(baseline)
        base = b.row(8, "age8", baseline, 0)
        with np.load(file) as data:
            rule = adaptive(b, data["coverage"], data["track_counts"])
        for name, route in [("rule", rule)] + [(f"age{a}", b.route(a)) for a in (7, 8, 9, 10)]:
            row = b.row(8, name, route, int(np.sum(route.actions != baseline.actions)))
            for k in METRICS:
                row[k + "_ratio"] = row[k] / base[k]
            rows.append(row)
    save_rows(OUT/"windows.csv", rows)
    summary = []
    for domain in ("all", "kitti", "vbr", "7scenes"):
        for name in ("age7", "age8", "age9", "age10", "rule"):
            subset = [r for r in rows if r["policy"] == name and
                      (domain == "all" or domain == r["seq"].split("/")[0])]
            summary.append(dict(domain=domain, policy=name, windows=len(subset),
                                calls=sum(r["calls"] for r in subset),
                                failures=sum(r["failures"] for r in subset),
                                **{k + "_ratio":group_mean(subset, k + "_ratio") for k in METRICS}))
    save_rows(OUT/"summary.csv", summary)


if __name__ == "__main__":
    main()
