import sys,glob,numpy as np
sys.path.insert(0,'experiments/key4_refresh_value')
from metrics import _alignment
from collections import Counter
cs=Counter()
for f in glob.glob('outputs/key4_refresh_value/pairs/*.npz'):
 with np.load(f) as l:d=dict(l)
 P,c,r,ok,M,G=d['native_pose'],d['commit'],d['regular'],d['ok'],d['match_pose'],d['gt_pose'];s,R,t=_alignment(P,G)
 def roll(drop):
  a=0;pred=[P[0]];src=[0]
  for i in range(1,len(P)):
   src.append(a)
   if c[i] or (r[i] and i!=drop):
    pred.append(P[i])
    if r[i]:a=i
   elif ok[i,i-a]:pred.append(M[i,i-a])
   else:a=i;pred.append(P[i])
  return np.linalg.norm(s*np.array(pred)[:,:3,3]@R.T+t-G[:,:3,3],axis=1),src
 e,a=roll(-1)
 for i in np.where(r&~c)[0]:
  if i==0 or i>=len(P)-4 or not ok[i,i-a[i]]:continue
  x,_=roll(i);v=x-e;now=v[i];future=v[i+1:i+5].mean()
  cs['all']+=1
  if abs(now)>1e-7 and abs(future)>1e-7:cs['nonzero']+=1
  if now*future<0:cs['opp']+=1
  if now<0 and future>0:cs['future_only']+=1
  if now>0 and future<0:cs['current_only']+=1
print(cs)
