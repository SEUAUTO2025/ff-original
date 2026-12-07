"""CPU-only exact temporal baselines on existing state-pair tables; no search/fits.
Include route/count decomposition for live long traces whenever present.
"""
import sys,csv,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2];out=root/'outputs/key4_effect_v2/attribution';out.mkdir(exist_ok=True,parents=True)
base=root/'outputs/key4_effect_round';p0=root/'outputs/key4_refresh_value/pairs'
sys.path.insert(0,str(root/'experiments/key4_refresh_value'))
from metrics import teacher_scale,summarize_pose
def read(p):return list(csv.DictReader(p.open())) if p.exists() else []
def csvout(path,rows):
 if rows:
  with path.open('w') as fp:
   keys=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(fp,keys);w.writeheader();w.writerows(rows)
def nsum(rows,k):return sum(int(r[k]) for r in rows)
def main():
 pold=[p for p in sorted(p0.glob('*.npz')) if p.stem.startswith(('kitti-07_','7scenes-fire_','vbr-spagna_'))]
 pilots=sorted((base/'confirm/pairs').glob('*.npz'))
 clips={'holdout-6':pold,'pilot-3':pilots}
 control=root/'outputs/key4_effect_v2/controller'
 v2={}
 if (control/'frozen.json').exists():
  v2={(r['clip'],r['rule']):r for r in read(control/'eval.csv')}
  for name in ('blind_pairs','test_pairs','valid_pairs'):
   fresh=sorted((control.parent/name).glob('*.npz'))
   if fresh:clips['blind-new']=fresh;break
 vrow={r['clip']:r for r in read(base/'imitation/scores.csv') if r['method']=='imitation'}
 vrow.update({r['scene']:dict(r,depth=r['depth_pct']) for r in read(base/'imitation/fresh_confirm.csv') if r['method']=='imitation'})
 rr=[]
 for label,seq in clips.items():
  for f in seq:
   with np.load(f) as fz:z=dict(fz)
   ids,commit,reg,ok=z['ids'],z['commit'],z['regular'],z['ok'];n=len(ids)
   pay=int(commit[1:].sum());initial=1
   for policy in ('fixed','fixed_with_free_anchors','age4_free','learned_v1','learned_v2'):
    if policy.startswith('learned'):
     key=policy.replace('learned_','');V=(v2.get((f.stem,key)) or vrow.get(f.stem)) if key=='v1' else v2.get((f.stem,key))
     if not V:continue
     A,T,R,Z,F,S=[float(V[k]) for k in ('ate','tr','rot','depth','fallback','native')];F=int(F);S=int(S);sched=S-pay-initial-F
    else:
     a=0;P=[z['native_pose'][0]];zy=[0.];F=sched=0
     for i in range(1,n):
      age=i-a;flag=reg[i] if policy!='age4_free' else age>=4
      if commit[i] or flag:
       P.append(z['native_pose'][i]);zy.append(0.);sched+=not commit[i]
       if flag or (policy!='fixed' and commit[i]):a=i
      elif ok[i,age]:
       P.append(z['match_pose'][i,age]);zy.append(100*z['depth_rel'][i,age])
      else:
       P.append(z['native_pose'][i]);zy.append(0.);F+=1;a=i
     me=summarize_pose(np.stack(P),z['gt_pose'],teacher_scale(z['native_pose'],z['gt_pose']),native_poses=z['native_pose'])
     A,T,R,Z=me['ate_common_m'],me['rpe_translation_m'],me['rpe_rotation_deg'],np.mean(zy)
     S=pay+initial+sched+F
    rr.append(dict(split=label,clip=f.stem,frames=n,policy=policy,initial=initial,compulsory_writes=pay,other_planned_full=sched,match_fail_full=F,total_full=S,ate_m=A,rpe_translation_m=T,rpe_rotation_deg=R,depth_vs_native_pct=Z))
 csvout(out/'clock_baselines.csv',rr)
 def val(x,k):return sum(y[k] for y in x)
 tx=['# Where the speed comes from','', 'No fitting or benchmarking: replay of precomputed, original LK/PnP pairs. The first shared anchor counts as one full call, and is excluded from all other columns. F: original fixed raw periodic phase; F+: same phase but every official history write also resets the matching anchor; A4: every write/failure resets the anchor, full whenever age reaches four. A4 is an untuned baseline and is distinct from previously fitted age-three-with-merge. Source quality common native-aligned Sim3 for that clip. Learner v1 uses the frozen ridge on past coverage and image differences, mandatory writes always refresh. V2 only included if already frozen and scored. Prior short trials also examined A4 under the name age4_cov0.00; these are not claimed new results.','', '| subset, units = total full calls | F | F+ | A4 | learned v1 | learned v2 |','|---|---:|---:|---:|---:|']
 for key in clips:
  def vals(p,k):x=[r for r in rr if (r['split'],r['policy'])==(key,p)];return str(val(x,k)) if x else '—'
  tx.append('| '+key+' | '+' | '.join(vals(p,'total_full') for p in ('fixed','fixed_with_free_anchors','age4_free','learned_v1','learned_v2'))+' |')
 tx+=['','Subtract F−A4 to measure a clock rule’s reduction in redundant neural calls; compare A4−learned to see how many more/fewer were used for quality. This is route arithmetic, not a causal separation of wall-clock milliseconds or of image-only influence: the learned router also changes the clock policy and recovers from different match failures. Different geometry outcomes make attributing FPS solely to one factor inappropriate.','']
 long=[]
 for loc in sorted((root/'outputs/key4_effect_v2/long').glob('*/*/*/timing_and_route.npz')):
  ds,sc,method=loc.parts[-4:-1];d=np.load(loc);actions=d['actions'];N=len(actions)
  if not (loc.parent/'inference.json').exists():continue
  rec=json.loads((loc.parent/'inference.json').read_text());stride=int(np.ceil(rec['source_frames']/320));i=np.arange(N);write=(i<8)|((i>=8)&((i-8)%stride==0));nf=(actions!='match')
  assert np.all(nf[write]) and nf.sum()==rec['native']
  row=dict(dataset=ds,scene=sc,method=method,frames=N,compulsory_writes=int(write.sum()),other_planned_full=int((~write & (actions=='native')).sum()),match_fail_full=int((actions=='fallback').sum()),total_full=int(nf.sum()),fps=rec['fps'],fps_decode=rec['fps_with_decode_and_upload'])
  long.append(row)
 csvout(out/'long_live_counts.csv',long)
 if long:
  tx+=['## Recorded continuous sequences','','Counts include initialization writes; FPS discards 64 warmup frames. Only completed, actually recorded runs appear here. Source streams use their actual total length to schedule Uniform320 writes; Colosseo is evaluated on the first 768 frames.','', '| scene | method | mandatory | other planned | fallback | total full | FPS |','|---|---|---:|---:|---:|---:|---:|']
  for r in long:tx.append('| {scene} | {method} | {compulsory_writes} | {other_planned_full} | {match_fail_full} | {total_full} | {fps:.2f} |'.format(**r))
 # Pair measured durations by frame, with identical warmup removal as the live harness.
 # Result is an accounting identity across the two runs (not a controlled per-call microbenchmark).
 spent=[]
 for fixed in sorted((root/'outputs/key4_effect_v2/long').glob('*/*/fixed/timing_and_route.npz')):
  learned=fixed.parent.parent/'fast/timing_and_route.npz'
  if not learned.exists():continue
  with np.load(fixed) as raw, np.load(learned) as fast:
   k0,k1=raw['actions'][64:],fast['actions'][64:];ms=(raw['model'][64:]-fast['model'][64:])*1000
   n=len(ms);assert n==len(k1)
   for a,b in sorted(set(zip(k0,k1))):
    sel=(k0==a)&(k1==b)
    spent.append(dict(dataset=fixed.parts[-4],scene=fixed.parts[-3],fixed_action=a,v1_action=b,frames=int(sel.sum()),mean_saved_ms_on_group=float(ms[sel].mean()),weighted_saved_ms_per_frame=float(ms[sel].sum()/n)))
 csvout(out/'paired_live_timing.csv',spent)
 if spent:
  tx+=['','Per-frame signed runtime accounting for paired fixed/v1 sequences is in paired_live_timing.csv. Group contributions sum to mean fixed latency minus mean v1 latency over warm frames. Paired actions occur on the same source frame and may have different reference ages. Traces were recorded in separate live passes.']
 (out/'report.md').write_text('\n'.join(tx)+'\n')
 print('\n'.join(tx[:11]),flush=True)
if __name__=='__main__':main()
