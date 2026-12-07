"""Inventory ordinary refreshes available to A4/A8, independent of output quality."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'evaluation/lingbot2_vs_abot_20261130/data'
OUT = ROOT / 'outputs/adaptive_refresh_restart'

def count_on_clock(n, gap, period):
    last = 0
    extra = 0
    must_write = set(range(8)) | set(range(8,n,gap))
    for i in range(1,n):
        if i in must_write:
            last = i
        elif i-last >= period:
            extra += 1
            last = i
    return extra

def run():
    rows = []
    for path in sorted(DATA.glob('*/*/manifest.json')):
        with path.open() as infile:
            manifest = json.load(infile)
        n = manifest['frames']
        gap = math.ceil(n/320)
        rows.append(dict(seq=str(path.parent.relative_to(DATA)),frames=n,write_stride=gap,
                         scheduled_A4_no_failure=count_on_clock(n,gap,4),
                         scheduled_A8_no_failure=count_on_clock(n,gap,8)))
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT/'opportunities.csv').open('w') as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for domain in ('kitti','vbr','7scenes'):
        group = [r for r in rows if r['seq'].startswith(domain+'/')]
        print(domain, len(group), {h:sum(r[f'scheduled_A{h}_no_failure']>0 for r in group) for h in (4,8)})

if __name__ == '__main__':
    run()
