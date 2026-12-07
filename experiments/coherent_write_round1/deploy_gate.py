import csv
import json
import math
import statistics
import sys
from pathlib import Path
root = Path(__file__).resolve().parents[2] / 'outputs/write_value_round1/coherence'
with (root / 'by_scene.csv').open() as src:
    rows = list(csv.DictReader(src))
result = {}
for direction, sign in [('aligned',1), ('split',-1)]:
    metrics = {}
    for key in ('translation','rotation','depth'):
        ratios = [float(x['coherent_split_ratio'])**sign for x in rows if x['metric'] == key]
        metrics[key] = {'ratio': statistics.geometric_mean(ratios), 'wins': sum(x<1 for x in ratios)}
    passed = (all(r['ratio'] <= 1.05 for r in metrics.values()) and
              any(r['wins'] >= 5 and r['ratio'] <= .95 for r in metrics.values()))
    result[direction] = dict(passed=passed, metrics=metrics)
(root/'deployment_trigger.json').write_text(json.dumps(result, indent=2))
sys.exit(0 if any(x['passed'] for x in result.values()) else 3)
