"""Frame-paired temporal block bootstrap. This estimates uncertainty within observed clips only."""
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/write_value_round1/relay/live'
PAIRS = [('4-stock_direct', '8-stock_direct'), ('8-stock_direct', '8-stock_relay'),
         ('4-stock_direct', '8-stock_relay'), ('8-fixed_equal', '8-fixed_relay')]


def interval(folder, baseline, candidate, rng):
    times = []
    for rep in (0, 1):
        streams = []
        for policy in (baseline, candidate):
            with np.load(folder/f'r{rep}'/(policy+'.npz')) as data:
                raw = data['times'][32:]
            streams.append(np.stack([raw.sum(1), raw[:,1]], -1))
        times.append(streams)
    times = np.asarray(times)
    n = times.shape[2]
    block = 32
    # Complete overlapping blocks with circular boundary handling. Draw indices in
    # common across methods and repeats to keep motion and frame decode paired.
    starts = rng.integers(n, size=(5000, int(np.ceil(n/block))))
    index = ((starts[:,:,None]+np.arange(block))%n).reshape(len(starts),-1)[:,:n]
    original = times.mean(2)
    center = np.exp(np.log(original[:,0]/original[:,1]).mean(0))
    scores = []
    for ids in np.array_split(index,50):
        averages = times[:,:,ids,:].mean(3)
        scores.extend(np.exp(np.log(averages[:,0]/averages[:,1]).mean(0)))
    bounds = np.quantile(scores, [.025, .975], axis=0)
    return [{'metric': key, 'speedup': center[j], 'low95': bounds[0,j], 'high95': bounds[1,j]}
            for j,key in enumerate(['file_to_cpu','pipeline'])]


def main():
    cases = json.loads((OUT/'plan.json').read_text())['cases']
    rows = []
    for _,seq,_ in cases:
        folder = OUT/seq.replace('/','-')
        for a,b in PAIRS:
            for sample in interval(folder,a,b,np.random.default_rng(226)):
                rows.append(dict(sequence=seq,baseline=a,candidate=b,**sample))
    with (OUT/'timing_intervals.csv').open('w') as out:
        w=csv.DictWriter(out,rows[0].keys());w.writeheader();w.writerows(rows)


if __name__=='__main__':
    main()
