"""Predeclared promotion of secondary, single-output geometry combinations."""
import argparse
import csv
import json
from statistics import mean

from select_layouts import CONFIRM, OUT, persisted

DEST = OUT / 'directional_promotion'


def evaluate_gate():
    path = OUT / 'directional_check.csv'
    if not path.exists():
        raise SystemExit(3)
    with path.open() as f:
        rows = [r for r in csv.DictReader(f) if r['split'] == 'confirm']
    if len(rows) != 2 * len(CONFIRM):
        raise SystemExit(3)
    decisions = {}
    selected = {}
    for budget in (4, 8):
        subset = [r for r in rows if int(r['budget']) == budget]
        assert len(subset) == len(CONFIRM) and {r['scene'] for r in subset} == set(CONFIRM)
        assert all(len({r[k] for r in subset}) == 1 for k in ('baseline', 'directional'))
        baseline, candidate = [json.loads(subset[0][k]) for k in ('baseline', 'directional')]
        risk_base = mean(float(r['risk_baseline']) for r in subset)
        risk_direction = mean(float(r['risk_directional']) for r in subset)
        wins = [r['scene'] for r in subset if float(r['risk_directional']) < float(r['risk_baseline'])]
        datasets = sorted({s.split('/')[0] for s in wins})
        gain = 1 - risk_direction / risk_base if risk_base > 0 else 0.
        passed = bool(risk_base > 0 and gain >= .10 and len(wins) >= 4 and len(datasets) >= 2)
        decisions[str(budget)] = dict(single=baseline, directional=candidate, base_risk=risk_base,
            directional_risk=risk_direction, relative_reduction=gain, winning_scenes=wins,
            winning_datasets=datasets, pass_gate=passed)
        if passed:
            selected[str(budget)] = dict(single=baseline, interaction=candidate)
    DEST.mkdir(parents=True, exist_ok=True)
    persisted(DEST / 'gate.json', decisions, True)
    arms = list(dict.fromkeys(tuple(arm) for plan in selected.values() for arm in plan.values()))
    persisted(DEST / 'layouts.json', arms, True)
    # Reuse the main report's risk and timing calculations unchanged.
    persisted(DEST / 'layout_selection.json', dict(by_budget=selected), True)
    report(None)
    print('triggered budgets', list(selected),flush=True)


def report(full_decisions):
    gates = json.loads((DEST / 'gate.json').read_text())
    rows = ['# 方向合成布局的按条件连续复测','',
            '| 删块数 | 24帧单删排名风险 | 24帧方向布局风险 | 降低 | 改善段数 | 改善数据集 | 触发连续复测 |',
            '|---:|---:|---:|---:|---:|---|---|']
    for budget, r in gates.items():
        rows.append(f"| {budget} | {r['base_risk']:.4f} | {r['directional_risk']:.4f} | {100*r['relative_reduction']:.1f}% | {len(r['winning_scenes'])}/6 | {', '.join(r['winning_datasets'])} | {'是' if r['pass_gate'] else '否'} |")
    if full_decisions:
        with (DEST/'runtime_quality.csv').open() as f:
            runtime={r['arm']:r for r in csv.DictReader(f)}
        rows.extend(['','每段从24个固定普通帧扩展为96个连续输入，包含全部提交帧。使用相同的6段。FPS由两轮GPU同步墙钟的总时间计算。','',
            '| 删块数 | 连续排名风险 | 连续方向风险 | 降低 | 改善段数 | 原版 FPS | 排名 FPS | 方向 FPS | 方向相对原版 |',
            '|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for budget,r in full_decisions.items():
            base=runtime[r['single']];direct=runtime[r['interaction']]
            rows.append(f"| {budget} | {r['single_risk']:.4f} | {r['interaction_risk']:.4f} | {100*r['relative_reduction']:.1f}% | {len(r['winning_scenes'])}/6 | {float(runtime['native']['fps']):.2f} | {float(base['fps']):.2f} | {float(direct['fps']):.2f} | {float(direct['speedup']):.3f}× |")
    elif not any(r['pass_gate'] for r in gates.values()):
        rows.extend(['','两档均未触发，连续评测按预定条件结束。'])
    (DEST / 'report.md').write_text('\n'.join(rows)+'\n')


def summarize():
    import score_dense, final_readout, timing_summary
    # score_dense checks native archive and matching sparse predictions even though
    # all dense outputs and timings from this secondary run stay under DEST.
    sparse=DEST/'runs/multi'
    if not sparse.exists():
        sparse.symlink_to(OUT/'runs/multi',target_is_directory=True)
    score_dense.OUT=DEST
    score_dense.main()
    timing_summary.OUT=DEST
    timing_summary.summarize()
    final_readout.OUT=DEST
    _,decision,_=final_readout.main()
    report(decision)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('gate','summarize'))
    args=p.parse_args()
    (evaluate_gate if args.mode=='gate' else summarize)()
