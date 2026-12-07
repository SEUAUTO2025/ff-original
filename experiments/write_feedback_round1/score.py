"""Frozen, scene-macro, chronological evaluation of causal risk scores on matched actions."""
import argparse,csv,hashlib,json
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata
from collect import CASES,OUT

MOTION=['photo_flow','motion_translation','motion_rotation','pnp_noise','support']
DIS=['innovation','res_translation','res_rotation']
def read(split):
    with (OUT/(split+'.csv')).open() as f:rr=list(csv.DictReader(f))
    for r in rr:
        for k,v in list(r.items()):
            if k not in ('scene','split','mode'):r[k]=float(v)
    return rr
def byscene(rows):
    d=defaultdict(list)
    for x in rows:d[x['scene']].append(x)
    return d
def corr(x,y):
    x=rankdata(x);y=rankdata(y)
    if np.std(x)<1.e-8 or np.std(y)<1.e-8:return 0.
    return float(np.corrcoef(x,y)[0,1])
def auc(x,y):
    mask=y>=np.median(y)
    if np.all(mask):return .5
    dx=x[mask,None]-x[~mask]
    return np.mean((dx>0)+.5*(dx==0))

def entry(r,mode,source='now'):
    transform=lambda x:np.log1p(np.maximum(0.,x))
    def sig(pref,keys):
        return [transform(r[pref+'_'+k]*(100 if 'translation' in k else 1)) for k in keys]
    clk=[transform(r['spacing_before']),transform(r['now_dt']),r['now_read_write'],transform(r['native_time']/16)]
    motion=sig('now',MOTION);hist=sig('ema',DIS)
    if mode=='clock':return clk
    if mode=='motion':return clk+motion
    if mode=='past':return hist
    if mode=='base':return clk+motion+hist
    if mode=='lag':source='old'
    readable=sig(source,DIS)
    return clk+motion+hist+readable+list(np.array(readable)-np.array(hist))

def fit(rows,mode):
    Xs=[];ys=[];ww=[]
    for scene,gr in byscene(rows).items():
        x=np.array([entry(r,mode) for r in gr]);y=np.log1p([r['delta_px'] for r in gr])
        # Static scene effects cannot enter this prediction. Estimate only slopes within each video.
        good=np.isfinite(x).all(1)&np.isfinite(y)
        if good.sum()<3:continue
        x=x[good];y=y[good];Xs.extend(x-x.mean(0));ys.extend((y-y.mean())/max(y.std(),.1));ww.extend(np.repeat(1/len(y),len(y)))
    x=np.array(Xs);y=np.array(ys);w=np.array(ww);w/=w.sum()
    sd=np.maximum(np.sqrt(w@(x*x)),.025);x=np.clip(x/sd,-5,5)
    coef=np.linalg.solve((x.T*w)@x+.75*np.eye(x.shape[1]),(x.T*w)@y)
    return dict(scale=sd.tolist(),coef=coef.tolist(),n=len(y))

def score(r,m,model):
    if m=='fixed':return r['now_innovation']
    if m=='old_fixed':return r['old_innovation']
    if m=='ema_fixed':return r['ema_innovation']
    if m=='novelty':return (r['now_innovation']+.1)/(r['ema_innovation']+.1)
    if m=='time':return r['native_time']
    if m=='scene_only':return 0.
    source='now'
    if m in ('control_native','control_age4'):source=m.split('_')[1];m='aug'
    a=np.array(entry(r,m,source));obj=model[m];return float((a/obj['scale'])@obj['coef'])

def freeze():
    model={k:fit(read('fit'),k) for k in ('clock','motion','past','base','aug','lag')}
    lock=dict(protocol='Before any holdout output: Three separate fit scenes. Strict intersection at j and nearest native bracketing reads r<j<u, all three trajectories show that r,u are genuine. Main target is median reprojection disagreement, in pixels, between clock and native_matched relative motions r→u at a regular grid of 3D points. For scoring, compare within each video with at least 8 observations, macro-average videos, report stationary circular-shift permutation and within-video lag-minus-current read controls. Exact same action types at r and u are reported. The feedback input at r, observed prior to j, never uses the native_matched or Age4 teacher; both provide evaluation-only counterfactual controls. Distinct warmed clocks have accrued different histories. Only first fork with identical prefix isolates the effect of that omission.',
              probe='Extra GT translation/rotation RPE vs native_matched over r→u, and increase of native-relative median depth error. Signed increases are harmful, regardless of magnitude of unsigned policy drift.',
              selection='Promote only if within-scene mean Spearman >=0.30 on held clock runs for pixel-drift prediction, gain >=0.10 over matching clock/motion/history-only model, and >=0.05 over lagged current-feature substitute. Need positive signed GT or depth-growth risk as supporting evidence and positive incident direction in >=2 datasets. A positive signal warrants matched-state interventions and never alone justifies causal performance claims.',
              cases=CASES,model=model,source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [__file_as_path(),__file_as_path().with_name('collect.py')]})
    p=OUT/'locked.json'
    if p.exists():assert json.loads(p.read_text())==lock
    else:p.write_text(json.dumps(lock,indent=2))
    print('frozen', {k:v['n'] for k,v in model.items()},flush=True)

def __file_as_path():
    from pathlib import Path
    return Path(__file__)
NAMES=['scene_only','time','clock','motion','past','base','old_fixed','ema_fixed','lag','fixed','novelty','aug','control_native','control_age4']
def evaluate(split,locked):
    rows=read(split);model=locked['model']
    for r in rows:r.update({m:score(r,m,model) for m in NAMES})
    summaries=[];details=[]
    for exact in (False,True):
        # Fair controls share exactly the same events and outcomes, including external-teacher controls.
        data=[r for r in rows if (not exact or r['exact']) and all(np.isfinite(r[k]) for k in NAMES)]
        clusters={s:gr for s,gr in byscene(data).items() if len(gr)>=8}
        for target in ('delta_px','delta_t','delta_r','gt_trans_extra','gt_rot_extra','depth_growth','depth_next'):
            groups={s:(np.array([r[target] for r in gr]),{k:np.array([r[k] for r in gr]) for k in NAMES}) for s,gr in clusters.items()}
            for m in NAMES:
                rho=[];roc=[];diff=[];null=[];wins=0
                for s,(y,xs) in groups.items():
                    x=xs[m];v=corr(x,y);roc.append(auc(x,y));rho.append(v);wins+=int(v>0)
                    diff.append(corr(np.diff(x),np.diff(y)))
                    null.append(np.array([corr(np.roll(x,k),y) for k in range(len(x))]))
                    details.append(dict(split=split,exact=exact,target=target,metric=m,scene=s,n=len(x),rho=v,auc=roc[-1],rho_change=diff[-1]))
                if rho:
                    rng=np.random.default_rng(20261205)
                    pn=np.mean([a[rng.integers(0,len(a),2000)] for a in null],axis=0)
                    summaries.append(dict(split=split,exact=exact,target=target,metric=m,scenes=len(rho),events=sum(len(v[0]) for v in groups.values()),
                        positive_scenes=wins,rho=np.mean(rho),auc=np.mean(roc),rho_change=np.mean(diff),p_cyclic=(1+np.sum(pn>=np.mean(rho)))/2001))
    return rows,summaries,details
def save(name,rows):
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def main():
    p=argparse.ArgumentParser();p.add_argument('step',choices=['freeze','test']);a=p.parse_args()
    if a.step=='freeze':freeze();return
    locked=json.loads((OUT/'locked.json').read_text())
    sources=[__file_as_path(),__file_as_path().with_name('collect.py')]
    assert all(locked['source'][p.name]==hashlib.sha256(p.read_bytes()).hexdigest() for p in sources)
    records=[];summary=[];details=[]
    for split in CASES:
        rr,ss,dd=evaluate(split,locked);records+=rr;summary+=ss;details+=dd
    save('all_events.csv',records);save('summary.csv',summary);save('by_scene.csv',details)
    for x in summary:
        if x['split']=='held' and x['exact'] and x['metric'] in ('aug','base','lag','fixed','time','scene_only','control_native') and x['target'] in ('delta_px','gt_trans_extra','gt_rot_extra','depth_growth'):
            print(x['target'],x['metric'],x['events'],x['scenes'],np.round([x['rho'],x['auc'],x['p_cyclic']],3),flush=True)
if __name__=='__main__':main()
