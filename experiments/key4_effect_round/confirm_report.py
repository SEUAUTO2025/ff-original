from pathlib import Path
import json,csv,numpy as np
OUT=Path(__file__).resolve().parents[2]/'outputs/key4_effect_round/confirm'
def render():
 timing=sorted((OUT/'timing').glob('*.json')); kept=[]; cliprows=[]
 for f in timing:
  if 'partial.' in f.name:continue
  r=json.loads(f.read_text());s=r['summary']; rows=json.loads((OUT/f'{f.stem}.replay.json').read_text());b=s['fixed'];key=f.stem.split('_159')[0]
  for k,p in s.items():
   cliprows.append(dict(clip=key,policy=k,fps=p['fps'],speedup=p['ratio_vs_fixed'],n_native=p['native'],ate=p['ate'],ate_delta_m=p['ate']-b['ate'],angle=p['rpe_rotation_deg'],depth=p['depth_pct'],p95_ms=p['p95_ms']))
  guard=rows['selected'];off=rows['same_clock_no_coverage'];kept.append(dict(clip=key,changed=bool(any(abs(guard[k]-off[k])>1e-9 for k in guard)),native_delta=guard['native_count']-off['native_count'],ate_delta=guard['ate_common_m']-off['ate_common_m'],depth_delta=guard['teacher_depth_absrel_pct']-off['teacher_depth_absrel_pct']))
 if not cliprows:return
 for name,data in [('timing_quality.csv',cliprows),('guard_ablation.csv',kept)]:
  fp=OUT/name;t=fp.with_suffix('.tmp')
  with t.open('w') as h:
   w=csv.DictWriter(h,data[0].keys());w.writeheader();w.writerows(data)
  t.replace(fp)
 print(json.dumps({'n_clips':len(kept),'coverage_changes_clips':sum(x['changed'] for x in kept),'live':cliprows,'guard_ablation':kept},indent=1))
if __name__=='__main__':render()
