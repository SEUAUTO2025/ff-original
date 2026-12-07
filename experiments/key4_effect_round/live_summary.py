"""Rebuild a per-sequence summary of independent card timings."""
import csv,json
from pathlib import Path
root=Path(__file__).resolve().parents[2];out=root/'outputs/key4_effect_round'
tables=[]
for cohort,f in [('prior',x) for x in (out/'live').glob('*.json')]+[('fresh',x) for x in (out/'confirm/timing').glob('*.json')]:
 if f.suffixes[-2:]==['.partial','.json']:continue
 d=json.loads(f.read_text());runs=d['runs']; b=d['summary']['fixed']
 for k in ['fixed','clock','adaptive']:
  s=d['summary'][k];rr=[r for r in runs if r['policy']==s.get('identical_to',k)]
  tables.append(dict(cohort=cohort,dataset=d['dataset'],scene=d['scene'],start=d['start'],length=d['length'],policy=k,
       fps=s['fps'],speedup_vs_key4=s['ratio_vs_fixed'],p95_ms=s['p95_ms'],fps_rep1=rr[0]['fps'],fps_rep2=rr[-1]['fps'],
       native_full_with_initial=s['native'],paid=rr[0]['paid'],fallback=rr[0]['failed'],
       ate_m=s['ate'],rpe_trans_m=s['rpe_translation_m'],rpe_rot_deg=s['rpe_rotation_deg'],depth_vs_native_pct=s['depth_pct'],
       ate_rel=s['ate']/b['ate'],depth_change_pp=s['depth_pct']-b['depth_pct'],all_runs_replay_parity=all(r['pairs_agree'] for r in rr)))
if tables:
 f=out/'live_summary.csv';tmp=f.with_suffix('.partial')
 with tmp.open('w',newline='') as g:
  wr=csv.DictWriter(g,fieldnames=tables[0]);wr.writeheader();wr.writerows(tables)
 tmp.replace(f)
 for r in tables:print(r['cohort'],r['scene'],r['policy'],round(r['fps'],2),round(r['ate_m'],4),round(r['depth_vs_native_pct'],3))
