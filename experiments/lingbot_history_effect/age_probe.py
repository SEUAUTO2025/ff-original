"""Same query images, same times/count of shared writes; perturb distant vs near history separately."""
import pilot as p
from pathlib import Path
import numpy as np, torch
out=p.OUT/'age';out.mkdir(exist_ok=True,parents=True)
p.SUP=[202,204,206,208,210,212]
p.REF=[213,214,215];p.TEST=list(range(216,228))
old1=[22,26,30,34,38,42];old2=[37,38,39,40,41,42];bridge=list(range(46,177,2))
near1=[180,184,188,192,196,200];near2=[195,196,197,198,199,200]
mods={'both_spread':old1+bridge+near1,'old_cluster':old2+bridge+near1,'recent_cluster':old1+bridge+near2}
splits=[('7scenes/chess_seq-03',20),('7scenes/redkitchen_seq-03',40),('kitti/02',400),('kitti/07',88)]
def main():
 torch.set_num_threads(2);model=p.load_probe_model();rows=[]
 for s,st in splits:
  seq=p.open_sequence(s);res={}
  for m,ids in mods.items():
   f=out/(s.replace('/','_')+'_'+m+'.npz')
   if not f.exists():
    a,b=p.branch(model,seq,st,ids);np.savez_compressed(f,P=a,Z=b)
   with np.load(f) as a:res[m]=a['P'],a['Z']
  for m in list(mods)[1:]:
   rows.append(dict(seq=s,start=st,arm=m,**p.apply_analysis(res['both_spread'],res[m])))
  p.save(out/'results.json',{'rows':rows})
  print(s,st,'scored',flush=True)
if __name__=='__main__':main()
