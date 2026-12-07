from pathlib import Path
import json,csv,numpy as np
p=Path('outputs/lingbot_write_probe')
rows=[]
for f in sorted(p.glob('*_*.json')):
 ds,scene,start,mode=f.stem.split('_');r=json.loads(f.read_text());x=np.array(r['rows'])
 rows.append(dict(dataset=ds,scene=scene,start=int(start),method=mode,reused=r['reuse'],rot_deg=x[1:,1].mean(),translation_native=x[1:,2].mean(),depth_percent=x[1:,3].mean()*100,**{'rot_h'+str(h):x[h,1] for h in [1,4,16,32]}))
if rows:
 with (p/'summary.csv').open('w') as f:
  w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
 for r in rows:print(r['dataset'],r['start'],r['method'],round(r['rot_deg'],4),round(r['depth_percent'],4))
