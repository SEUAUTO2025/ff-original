import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
rows=[]
for path in sorted((ROOT/'results').glob('*/*/lingbot2/inference.json')):
 meta=json.loads(path.read_text());N=meta['frames'];key=np.zeros(N,bool);key[meta['native']['persistent_raw_ids']]=True
 # Edge ending at raw frame i: prior frame committed => this call sees newly updated state.
 masks={'after_commit':key[:-1], 'same_committed_context':~key[:-1]}
 valid=np.arange(1,N)>=9
 for model in ('abot','lingbot2'):
  folder=path.parent.parent/model
  errors=np.load(folder/'pose_errors.npz')
  row={'dataset':meta['dataset'],'scene':meta['scene'],'model':model,'frames':N,'key_interval':int(np.ceil(N/320))}
  for field in ('rpe_translation','rpe_rotation_deg'):
   a=errors[field]
   row[field]={'rmse':float(np.sqrt(np.mean(a[valid]**2))),'median':float(np.median(a[valid])),'p95':float(np.percentile(a[valid],95)),
    'top1pct_squared_error_share':float(np.sort(a[valid]**2)[-max(1,int(valid.sum()*.01)):].sum()/np.sum(a[valid]**2))}
   for name,mask in masks.items():
    mask=mask&valid
    row[field][name]={'fraction':float(mask.sum()/valid.sum()),'rmse':float(np.sqrt(np.mean(a[mask]**2))) if mask.any() else None,
     'squared_error_share':float(np.sum(a[mask]**2)/np.sum(a[valid]**2))}
  rows.append(row)
(ROOT/'rpe_analysis/diagnostics.json').write_text(json.dumps(rows,indent=2))
for d in ('kitti','vbr','7scenes'):
 print('\n',d)
 for model in ('abot','lingbot2'):
  subset=[r for r in rows if r['dataset']==d and r['model']==model]
  print(model,'sequences',len(subset))
  for field in ('rpe_translation','rpe_rotation_deg'):
   print(field,{k:round(float(np.mean([r[field][k] for r in subset])),4) for k in ('rmse','median','p95','top1pct_squared_error_share')})
   for name in masks:
    print(name,{k:round(float(np.mean([r[field][name][k] for r in subset if r[field][name][k] is not None])),4) for k in ('fraction','rmse','squared_error_share')})
