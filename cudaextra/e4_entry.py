import atexit
import json
from pathlib import Path
import runpy
import sys

from metric_relay.e4_graphs import install
report = {}
install(report)
output = Path(sys.argv[sys.argv.index('--output')+1])
def save():
    if output.exists():
        (output/'graphs.json').write_text(json.dumps(report, indent=2))
atexit.register(save)
mode = sys.argv.pop(1)
if mode == 'accuracy':
    runpy.run_path('prefetch.py', run_name='__main__')
elif mode == 'benchmark':
    runpy.run_module('tools.benchmark', run_name='__main__')
elif mode == 'test':
    runpy.run_module('metric_relay.experiment', run_name='__main__')
else:
    raise ValueError(mode)
