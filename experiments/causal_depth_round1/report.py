from pathlib import Path
import json,importlib.util,csv
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/write_value_round1/depth_refresh';p=ROOT/'experiments/motion_writer_round1/score.py'
spec=importlib.util.spec_from_file_location('motion_common_score',p);common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common);common.DEST=OUT
for folder in (OUT/'test').glob('7scenes-*'):
    cloud=folder/'cloud.json';expected={p.stem for p in folder.glob('*.npz') if p.with_suffix('.json').exists()}
    if not cloud.exists() or set(json.loads(cloud.read_text())['scores'])!=expected:common.score_scene(folder)
common.tables();rows=list(csv.DictReader((OUT/'metrics.csv').open()));lines=['# Separate camera-memory and dense-depth refresh schedules','','All selected neural refreshes run the full backbone, exact camera head and native history. The prediction head supplies depth only on full dense refreshes. On a geometric reuse step the estimate uses native current pose and intrinsics and a causal reference depth. Failed ordinary PnP uses the full model in operational policies. The equal-budget ablation uses a noncommitting true camera with projected depth on such a failure. Registered point-cloud F1 is available only indoors.','', '| Sequence | Policy | Model FPS | File→GPU FPS | File→host FPS | × Age4 | ATE m | RPE translation m | RPE rotation ° | F1@5cm | GT depth AbsRel % | DPT calls / scheduled switch opportunities |','| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
for r in rows:
    def fmt(k,n):return f'{float(r[k]):.{n}f}' if r[k] else '—'
    m=json.loads((OUT/'test'/r['seq'].replace('/','-')/(r['policy']+'.json')).read_text());frac=f"{m['selective_dpt_calls']} / {m['scheduled_camera_calls']}" if 'selective_dpt_calls' in m else '—'
    lines.append('| '+' | '.join([r['seq'],r['policy'],fmt('fps',2),f"{m['fps_file_to_device']:.2f}",f"{m['fps_file_to_host']:.2f}",fmt('speedup',3),fmt('ate_m',4),fmt('rpe_m',4),fmt('rpe_deg',4),fmt('f1_5cm',2),fmt('depth_gt_pct',2),frac])+' |')
lines+=['','Periodic uses the total dense budget measured on the same-sequence support run and spreads it evenly across eligible scheduled neural events. This equal-budget comparator receives the aggregate count only. If fallback counts change, the final count may differ slightly. Model FPS includes projection, selection, depth readout and fallback. File→GPU includes actual file read, preprocessing and upload to returning native-resolution GPU prediction. File→host includes transferring complete pose, intrinsics, dense depth and confidence back to CPU. Export is outside these timers. OS file cache can be warm. Every candidate verifies its true commit poses against native Age4.']
(OUT/'report.md').write_text('\n'.join(lines)+'\n')

from contrasts import run as paired
paired()
