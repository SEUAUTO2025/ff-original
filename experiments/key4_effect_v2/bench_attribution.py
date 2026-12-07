"""Paired old/new timings split by the identical chosen route (short clips only)."""
from pathlib import Path
import json,csv,numpy as np
out=Path('outputs/key4_effect_v2/live');rows=[]
for f in sorted(out.glob('*_159.json')):
 d=json.loads(f.read_text());Z=np.load(f.with_suffix('.traces.npz'))
 for path in ('scheduled','commit_refresh','match','fallback','all'):
  row={'scene':d['scene'],'route':path}
  for pol in ('imitation','fast'):
   xr=[]
   for r in d['runs']:
    if r['policy']!=pol:continue
    i=r['rep'];t=Z[f'{i}_dt'][1:]; k=Z[f'{i}_kind'][1:]
    if path!='all':t=t[k==path]
    xr.extend(t)
   row[pol+'_n']=len(xr)//2;row[pol+'_ms']=round(1000*float(np.mean(xr)),5) if xr else None
  if row['imitation_n']:rows.append(row)
if rows:
 with (out/'attribution.csv').open('w') as fh:
  w=csv.DictWriter(fh,rows[0]);w.writeheader();w.writerows(rows)
