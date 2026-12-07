"""Evaluate frozen candidates with exact pair replay on additional never-selected clips (no fitting)."""
import argparse,json,csv
from pathlib import Path
from route import Clip
p=argparse.ArgumentParser(); p.add_argument('tables',type=Path,nargs='+'); p.add_argument('--out',type=Path,required=True);args=p.parse_args()
conf=json.loads(Path('outputs/key4_effect_round/route_selected.json').read_text())
pol={'fixed':{'family':'fixed'},'selected':conf['params'],'clock':conf['clock_params'],'guard_off':{**conf['params'],'risk':0},'age4':dict(family='age',period=4,minage=1,merge=0,risk=0)}
rows=[]
for f in args.tables:
 c=Clip(f)
 for label,params in pol.items():
  vals=c.run(params)
  rows.append(dict(table=f.stem,policy=label,ate_m=vals[0],trans_rpe_m=vals[1],rot_rpe_deg=vals[2],depth_vs_native_pct=vals[3],native=int(vals[4]),fail=int(vals[5]),frames=c.n))
args.out.parent.mkdir(exist_ok=True,parents=True);tmp=args.out.with_suffix('.tmp')
with tmp.open('w') as g:w=csv.DictWriter(g,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
tmp.replace(args.out)
