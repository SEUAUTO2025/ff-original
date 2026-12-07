from imitate import *
def main():
 Z=np.load(OUT/'frozen_fit.npz');param=[Z[k] for k in ('mu','sd','qt','w')];meta=json.loads((OUT/'frozen.json').read_text())
 rows=[]
 for f in sorted((OUT.parent/'confirm/pairs').glob('*.npz')):
  c=prepare(f); y=run(c,param,meta['threshold']); b=c.base
  for method,q in [('fixed',b),('imitation',y)]:
   rows.append(dict(scene=c.name,method=method,ate=q[0],tr=q[1],rot=q[2],depth_pct=q[3],native=int(q[4]),fallback=int(q[5])))
 print(rows)
 with (OUT/'fresh_confirm.csv').open('w') as fh:
  w=csv.DictWriter(fh,rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
