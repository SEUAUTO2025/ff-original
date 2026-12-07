import csv,hashlib,json,argparse
from collections import defaultdict
import numpy as np
from shared import OUT,MODES,CASES,save
from pathlib import Path
def read(file):
    with (OUT/file).open() as f:r=list(csv.DictReader(f))
    for x in r:
        for k in set(x)-{'scene','mode','actual'}:x[k]=float(x[k])
    return r
def summarize(split):
    rows=read(split+'.csv');meta=json.loads((OUT/(split+'.json')).read_text());out=[];pairs=[]
    for scene in meta:
        src=[r for r in rows if r['scene']==scene]
        fixed={(r['anchor'],r['age']):r for r in src if r['mode']=='direct'}
        for mode in MODES:
            for age in [1,4,8,12]:
                rr=[r for r in src if r['mode']==mode and r['age']==age]
                common=[(r,fixed[r['anchor'],r['age']]) for r in rr if r['accepted72'] and fixed[r['anchor'],r['age']]['accepted72']]
                def medrel(k):
                    if not common:return np.nan
                    x,y=np.array([[p[k],q[k]] for p,q in common]).T
                    return np.sqrt(np.mean(x*x))/max(1.e-8,np.sqrt(np.mean(y*y)))
                valid=[r for r in rr if r['accepted72']]
                rm=lambda k:np.sqrt(np.mean([r[k]**2 for r in valid])) if valid else np.nan
                xs=dict(scene=scene,mode=mode,age=age,windows=len(rr),pnp_fail=np.mean([1-r['pnp'] for r in rr]),cover_fail=np.mean([r['pnp']-r['accepted72'] for r in rr]),accepted=np.mean([r['accepted72'] for r in rr]),alive=np.mean([r['alive72'] for r in rr]),alive36=np.mean([r['alive36'] for r in rr]),accepted36=np.mean([r['accepted36'] for r in rr]),surviving_tracks=np.mean([r['points']/r['initial'] for r in rr]),common=len(common),rot_ratio=medrel('rotation_deg'),trans_ratio=medrel('translation_m'),accepted_rot=rm('rotation_deg'),accepted_trans=rm('translation_m'),cpu_ms=np.mean([r['lk_pnp_cpu_ms'] for r in rr]),wall_ms=np.mean([r['lk_pnp_wall_ms'] for r in rr]))
                if age in (4,8,12):
                    for grid in [36,72]:
                        cycles=[]
                        for anchor in meta[scene]['anchor_ids']:
                            cmd=[r for r in src if r['mode']==mode and r['anchor']==anchor and r['age']<age]
                            fail=next((int(r['age']) for r in cmd if not r['accepted'+str(grid)]),age)
                            attempts=[r for r in cmd if r['age']<=fail]
                            cpu=sum(r['lk_pnp_cpu_ms'] for r in attempts);wall=sum(r['lk_pnp_wall_ms'] for r in attempts)
                            cycles.append((cpu+meta[scene]['full_ms'],wall+meta[scene]['full_ms'],fail))
                        costs=np.sum(cycles,axis=0)
                        xs['cycle_cpu_ms'+str(grid)]=costs[0]/costs[2];xs['cycle_wall_ms'+str(grid)]=costs[1]/costs[2]
                        xs['mean_full_spacing'+str(grid)]=costs[2]/len(cycles)
                else:
                    for k in ('cycle_cpu_ms','cycle_wall_ms','mean_full_spacing'):
                        for g in ('36','72'):xs[k+g]=np.nan
                out.append(xs)
                if age==8:
                    d=np.array([r['alive72']-fixed[r['anchor'],r['age']]['alive72'] for r in rr])
                    pairs.append(dict(scene=scene,mode=mode,n=len(d),wins=int((d>0).sum()),losses=int((d<0).sum()),ties=int((d==0).sum())))
    save(OUT/(split+'_summary.csv'),out);save(OUT/(split+'_paired.csv'),pairs)
    return out
def contrast(rr,scene,mode,age=8):
    x,y=[next(r for r in rr if r['scene']==scene and r['mode']==m and r['age']==age) for m in (mode,'direct')]
    divide=lambda k:x[k]/y[k]
    return dict(delta=x['alive']-y['alive'],delta36=x['alive36']-y['alive36'],accepted=x['accepted']-y['accepted'],cost=divide('cycle_cpu_ms72'),wall=divide('cycle_wall_ms72'),rot=x['rot_ratio'],trans=x['trans_ratio'],direct_pnp=y['pnp_fail'],direct_cover=y['cover_fail'])
PROMOTE='Dev on KITTI02: >=5 percentage points additional through-age8 tracking survival on both sampled coverage grids, lower mean estimated per-covered-frame cycle CPU cost charging a real native fallback or end-of-cycle refresh, <=1.05x both common-accepted GT errors. On four disjoint test scenes: >=4pp macro average survival gain and >=3pp on at least one independent road; >=2 scenes better, mean cycle cost <=0.98x and both geometric-mean common errors <=1.05x. Finite shared windows do not establish live FPS; promote only for real GPU validation after existing jobs.'
def freeze():
    rr=summarize('dev');scores={}
    for m in MODES[1:]:
        scores[m]=contrast(rr,'kitti/02',m);x=scores[m];x['pass']=bool(min(x['delta'],x['delta36'])>=.05 and x['cost']<1 and x['rot']<=1.05 and x['trans']<=1.05)
    # Even when all fail, evaluate the best dev candidate once externally, labeling it rejected for live tests.
    order=sorted(scores,key=lambda k:(not scores[k]['pass'],-min(scores[k]['delta'],scores[k]['delta36']),scores[k]['cost']))
    rec=dict(hash=hashlib.sha256(Path(__file__).with_name('shared.py').read_bytes()).hexdigest(),summary_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),selection=order[0],results=scores,criterion=PROMOTE,cases=CASES,
        geometry='Same landmark ids, depth and intrinsics for 12 consecutive raw frames, 512x288 input. Direct raw-anchor LK; adjacent 2D relay; relay plus direct template refit; constant image-velocity seed with direct raw-anchor LK. PnP/RANSAC consensus and .8 visible-area gate identical. Approximate coverage with 36x64 and 72x128 grids derived from saved 36x64 real network depth; measured true fallback audit reported separately. Ground truth only scores.',
        timing='Fixed start risk sets with a hypothetical age8 refresh or one mandatory native at the first causal failure, whichever comes first. Charge measured CPU LK+PnP and native-forward median time. Omits common dense depth splat, anchor corner setup and image I/O; does not impose intervening original commits or represent a full online rollout. Actual cycle work and new anchors can differ.')
    p=OUT/'locked.json'
    if p.exists():assert json.loads(p.read_text())==rec
    else:p.write_text(json.dumps(rec,indent=2))
    print(order,scores)
def decide():
    rr=summarize('held');rec=json.loads((OUT/'locked.json').read_text());assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==rec['summary_hash']
    m=rec['selection'];res={s:contrast(rr,s,m) for s,_ in CASES['held']}
    v=list(res.values());geo=lambda k:np.exp(np.mean([np.log(x[k]) for x in v]))
    held=bool(np.mean([x['delta'] for x in v])>=.04 and sum(x['delta']>0 for x in v)>=2 and max(x['delta'] for s,x in res.items() if s.startswith('kitti'))>=.03 and np.mean([x['cost'] for x in v])<=.98 and geo('rot')<=1.05 and geo('trans')<=1.05)
    d=dict(selected=m,dev_pass=rec['results'][m]['pass'],held_pass=held,promote=held and rec['results'][m]['pass'],by_scene=res)
    (OUT/'decision.json').write_text(json.dumps(d,indent=2));print(d)
def main():
    p=argparse.ArgumentParser();p.add_argument('op',choices=['lock','held']);a=p.parse_args()
    if a.op=='lock':freeze()
    else:decide()
if __name__=='__main__':main()
