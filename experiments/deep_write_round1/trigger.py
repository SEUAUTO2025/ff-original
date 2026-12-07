from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/write_value_round1/deep_write';base=ROOT/'outputs/write_value_round1/prefix/natural';records={}
for seq in ('kitti-03','7scenes-office','vbr-colosseo_train0_processed_aligned'):
    events=json.loads((base/(seq+'.json')).read_text());cost=lambda r,k:np.mean(np.asarray(r['errors'][k])@np.array([1.,1.,4.]))
    records[seq]={k:float(np.mean([cost(r,k)/cost(r,'none') for r in events])) for k in ('shallow','middle','deep')}
ok=all(r['deep']<r['shallow'] for r in records.values());(OUT/'trigger.json').write_text(json.dumps(dict(run=ok,normalized=records),indent=2))
if not ok:(OUT/'not_triggered').touch();(OUT/'GPU_done').touch()
print('RUN' if ok else 'STOP')
