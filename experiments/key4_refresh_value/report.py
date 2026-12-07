"""Write summary, causal comparisons and marginal value of skipping one fixed refresh."""
import numpy as np, csv,json,itertools,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from metrics import rotation_rpe_deg
out=Path('outputs/key4_refresh_value')
def marginal(f):
 with np.load(f) as z:
  d={k:z[k] for k in z.files}
  n=len(d['ids']);g=d['ok'].shape[1]-1
  def act(drop):
   a=0;poses=[d['native_pose'][0]];errors=[0.];paid=0;gt=d['gt_pose']
   for i in range(1,n):
    if d['commit'][i] or (d['regular'][i] and i!=drop):
     p=d['native_pose'][i];paid+=int(not d['commit'][i]);err=0
     if d['regular'][i]:a=i
    elif i-a<=g and d['ok'][i,i-a]:p=d['match_pose'][i,i-a];err=d['depth_rel'][i,i-a]
    else:p=d['native_pose'][i];a=i;paid+=1;err=0
    poses.append(p);errors.append(err)
   P=np.array(poses);return rotation_rpe_deg(P[:-1],P[1:],gt[:-1],gt[1:])**2,np.array(errors),paid
  R,D,C=act(-1);rows=[]
  for i in np.where(d['regular']&~d['commit'])[0]:
   if i==0 or i>=n-4:continue
   r,z,c=act(i);rows.append(dict(clip=f.stem,index=int(d['ids'][i]),saved_calls=int(C-c),delta_sum_rot_sq=float((r-R).sum()),delta_sum_depth=float((z-D).sum())))
  return rows
def save(name,rows):
 if not rows:return
 p=out/name
 with p.open('w') as f:w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
def main():
 rows=[];mv=[];cs=[]
 for f in sorted((out/'pairs').glob('*.solve.json')):
  d=json.loads(f.read_text());title=f.name.split('.')[0]; group=title.split('-')[0]; seq=title.rsplit('_',1)[0]
  base=d['rows'][0]
  for typ in ['fixed_key4','native','gt_rotation_oracle','joint_oracle_1.0','near_uniform_budget']:
   for x in d['rows']:
    if x['policy']==typ:rows.append(dict(clip=title,dataset=group,policy=typ,paid=x['paid_total'],base_paid=base['paid_total'],native=x['native_total'],angle=x['rpe_rotation_deg'],trans=x['rpe_translation_m'],ate=x['ate_common_m'],depth=x['depth_teacher_absrel_pct']))
  with np.load(out/'pairs'/(title+'.npz')) as z:
   # primary/held-out split by whole sequence (two distinct start positions each).
   role='discovery' if seq in ['kitti-09','7scenes-chess','vbr-diag_train0_processed_aligned'] else 'heldout'
  fc=out/'pairs'/(title+'.causal.json')
  if fc.exists():
   for x in json.loads(fc.read_text()):cs.append(dict(clip=title,dataset=group,split=role,policy=x['policy'],paid=x['paid'],native=x['native'],angle=x['rpe_rotation_deg'],trans=x['rpe_translation_m'],ate=x['ate_common_m'],depth=x['depth_pct']))
  # Cache per-clip influence since rerunning full marginal sweep every report is unnecessary.
  mf=out/'pairs'/(title+'.marginal.json')
  if not mf.exists():mf.write_text(json.dumps(marginal(out/'pairs'/(title+'.npz'))))
  mv.extend(json.loads(mf.read_text()))
 save('oracle.csv',rows);save('causal.csv',cs);save('single_refresh.csv',mv)
 for g in ['kitti','vbr','7scenes']:
  r=[x for x in rows if x['dataset']==g and x['policy']=='fixed_key4']
  if not r:continue
  for typ in ['fixed_key4','gt_rotation_oracle','joint_oracle_1.0']:
   a=[x for x in rows if x['dataset']==g and x['policy']==typ and x['paid']==x['base_paid']]
   print(g,len(a),typ,[round(np.mean([u[k] for u in a]),4) for k in ['angle','trans','depth']])
if __name__=='__main__':main()
