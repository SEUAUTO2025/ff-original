"""Run the original full-KITTI evaluator on a resumable, editable candidate queue."""
import csv
import fcntl
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "evaluation/lingbot2_pruning_kitti"))
import run as evaluator
from layout import ALLOWED, candidate, read, save

OLD = evaluator.OUT
OUT = ROOT / "outputs/lingbot2_pruning_limit_resume"
PLAN = OUT / "queue.json"


def initialize():
    OUT.mkdir(exist_ok=True)
    if not PLAN.exists():
        raise ValueError(f"Missing queue at {PLAN}")
    target = OUT / "concurrency_trial/decision.json"
    target.parent.mkdir(exist_ok=True)
    if not target.exists():
        target.symlink_to(OLD / "concurrency_trial/decision.json")
    evaluator.OUT = OUT
    rows = {}
    totals = read(OUT / "completed.json") if (OUT / "completed.json").exists() else {}
    for rec in evaluator.records:
        loc = evaluator.BASE / "results/kitti" / rec["scene"] / "lingbot2"
        rows["original", rec["scene"]] = dict(candidate="original", blocks=0, scene=rec["scene"],
                                             frames=rec["frames"], **evaluator.stats(loc, rec))
    native = {k:float(np.mean([v[k] for v in rows.values()])) for k in (*evaluator.METRICS, "fps", "peak_gib")}
    if (OUT / "per_sequence.csv").is_file():
        with (OUT / "per_sequence.csv").open() as f:
            for row in csv.DictReader(f):
                if row["candidate"] != "original":
                    rows[row["candidate"],row["scene"]] = row
    evaluator.store_table(list(rows.values()))
    save(OUT / "baseline.json",native)
    return rows, totals, native


def prepare_entry(v):
    cid = v["id"]
    segments = v["cuts"]
    stages = [i for a,b in segments for i in range(a,b+1)]
    if 2*len(set(stages)) != v["blocks"] or stages != sorted(set(stages)) or not set(stages) <= set(ALLOWED):
        raise ValueError(f"Invalid skip stages {v}")
    if cid != candidate(v["blocks"],v["cuts"],v["kind"],v["method"])["id"]:
        raise ValueError(f"Invalid candidate id {cid}")
    old_spec = OLD / "specs" / (cid+".json")
    new_spec = OUT / "specs" / (cid+".json")
    if old_spec.exists() and not new_spec.exists():
        spec = read(old_spec)
        if any(spec[k] != v[k] for k in v):
            raise ValueError(f"Archived pruning spec differs for {cid}")
        save(new_spec,spec)
    for rec in evaluator.records:
        sc=rec["scene"]
        old = OLD / "results" / cid / sc
        dest = OUT / "results" / cid / sc
        if (old/"metrics.json").exists() and (old/"inference.json").exists() and not dest.exists():
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.symlink_to(old)


def condition_ok(entry, totals):
    test=entry.get("when")
    if test is None:
        return True
    previous={v["candidate"]["blocks"] for v in totals.values() if v["quality_pass"]}
    completed_budgets={v["candidate"]["blocks"] for v in totals.values()}
    required=set(test.get("require_budgets",[]))
    if not required <= completed_budgets:
        return False
    if "none_pass" in test and set(test["none_pass"]) & previous:
        return False
    if "any_pass" in test and not set(test["any_pass"]) & previous:
        return False
    return True


def report(totals, native):
    if not totals:
        return
    ranked=sorted(totals.values(),key=lambda t:(t["candidate"]["blocks"],t["macro"]["ate_m"]))
    lines=["# LingBot v2 全帧分段删层 · KITTI", "",
           f'原版 ATE 为 {native["ate_m"]:.3f} m。11 条完整序列等权平均，共 23,201 帧。判据沿用原实验，ATE 不超过原版的 1.10 倍。', "",
           "| 删除 block | 零基 stage 闭区间 | 补偿 | ATE (m) ↓ | 相对原版 | 平移 RPE (m) | 旋转 RPE (°) | KITTI 10 独卡 FPS | ATE 通过 |",
           "|---:|---|---|---:|---:|---:|---:|---:|---|"]
    for t in ranked:
        v,m=t["candidate"],t["macro"]
        lines.append(f'| {v["blocks"]} | {v["cuts"]} | {v["kind"]}/{v["method"]} | {m["ate_m"]:.3f} | {t["ratios"]["ate_m"]:.3f}× | {m["rpe_translation_m"]:.3f} | {m["rpe_rotation_deg"]:.3f} | {m["fps_kitti10_isolated"]:.2f} | {"是" if t["quality_pass"] else "否"} |')
    temp = OUT/'report.tmp'
    temp.write_text('\n'.join(lines)+'\n')
    temp.replace(OUT/'report.md')


def main():
    with (OUT/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows,totals,native=initialize()
        for item in read(OLD/"completed.json").values():
            archived=item["candidate"]
            if archived["id"] in totals:
                continue
            assert all((OLD/"results"/archived["id"]/r["scene"]/"metrics.json").exists()
                       for r in evaluator.records)
            prepare_entry(archived)
            evaluator.measure(archived,rows,native,totals)
        report(totals,native)
        while True:
            plan=read(PLAN)
            pending=[e for e in plan["candidates"] if e["id"] not in totals and condition_ok(e,totals)]
            if not pending:
                good=[e["candidate"]["blocks"] for e in totals.values() if e["quality_pass"]]
                summary=dict(largest_passing=max(good,default=0), completed=list(totals),
                             planned=len(plan["candidates"]))
                save(OUT/"final.json",summary)
                evaluator.status("complete",**summary)
                break
            entry=pending[0]
            v={k:entry[k] for k in ("id","blocks","cuts","kind","method")}
            prepare_entry(v)
            evaluator.measure(v,rows,native,totals)
            report(totals,native)


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        prev=read(OUT/"status.json") if (OUT/"status.json").exists() else {}
        evaluator.status("error",message=repr(exc),previous=prev)
        traceback.print_exc()
        raise
