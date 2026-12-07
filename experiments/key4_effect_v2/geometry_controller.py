"""Local age-four intervention from already-accepted geometry. No image or current teacher input."""
from pathlib import Path
import json, sys, itertools
import numpy as np
from train_controller import BASE, TABLES, OLD, DISCOVERY, KEYS, Clip, trainfiles, save

OUT = BASE/'geometry'
ALPHA = .035
METRIC_WEIGHTS = np.array([.45,.15,.20,.20])
CLOCK_DIM = 2
MAX_AGE = 6


def angle(r):
    v = np.array([r[2,1]-r[1,2], r[0,2]-r[2,0], r[1,0]-r[0,1]])
    return np.rad2deg(np.arctan2(np.linalg.norm(v), np.trace(r)-1))


def features(raw, stride, age, anchor, prev2, prev, last, cov2, cov, valid):
    # Here last/prev/prev2 are t-1/t-2/t-3 accepted poses. In early states missing steps repeat anchor.
    rem = (8-raw) % stride
    clock = [age/4, min(rem,9)/8]
    if not valid:
        return np.array(clock + [0.0]*9)
    a0,a1 = prev[:3,:3].T@last[:3,:3], prev2[:3,:3].T@prev[:3,:3]
    ravg = angle(anchor[:3,:3].T@last[:3,:3])/max(age-1,1)
    step,old = last[:3,3]-prev[:3,3],prev[:3,3]-prev2[:3,3]
    n1,n0 = np.linalg.norm(step),np.linalg.norm(old)
    # Double-zero speeds are stationary; a single vanishing step has no robust direction.
    ratio = 0. if max(n1,n0)==0 else (n1-n0)/max(n1+n0,1e-15)
    bend = 0. if min(n1,n0) < max(n1,n0)*1e-5 or min(n1,n0)==0 else 1-np.clip(step@old/(n1*n0),-1,1)
    a = angle(a0); b=angle(a1)
    rgap = (a-b)/(1+a+b)
    # Changes are only defined from age 3, at which point both increments exist.
    return np.array(clock+[np.log1p(ravg),np.log1p(a),rgap,np.log1p(angle(a0.T@a1)),ratio,bend,1-cov,cov2-cov,(1-cov)/max(age-1,1)])


def prep(f):
    c=Clip(f)
    c.fixed=c.run({'family':'fixed'})
    c.reach=np.zeros((c.n,MAX_AGE+1),bool)
    c.X=np.zeros((c.n,MAX_AGE+1,CLOCK_DIM+9),float)
    for i in range(1,c.n):
        for age in range(1,min(i,MAX_AGE)+1):
            ref=i-age
            # Other writes/failures after the given anchor would have promoted a new anchor.
            if age>1 and (not c.reach[i-1,age-1] or c.c[i-1] or not c.ok[i-1,age-1]):continue
            c.reach[i,age]=True
            prev_age=age-1; poses=[c.m[ref+max(a,0),max(a,0)] for a in (age-3,age-2,age-1)]
            c.X[i,age]=features(int(c.i[i]),c.stride,age,c.m[ref,0],*poses,
                    c.cov[i-2,age-2] if age>=3 else 1.,c.cov[i-1,age-1] if age>=2 else 1.,age>=3)
    c.age4 = run(c,None,None)
    den=np.maximum(.5*(np.r_[c.fixed[:3]**2,c.fixed[3]/100]+np.r_[c.age4[:3]**2,c.age4[3]/100]),1e-8)
    c.loss=np.zeros((c.n,MAX_AGE+1,2))
    for i,age in zip(*np.nonzero(c.reach)):
        for act in range(2):
            h = 0 if act==0 or not c.ok[i,age] else age
            c.loss[i,age,act]=np.dot(METRIC_WEIGHTS, np.array([c.a[i,h],c.tr[i-1,age-1,h],c.rr[i-1,age-1,h],c.dep[i,h] if h else 0])/den)
    return c


def teacher(c,lam):
    # Q of either first action, followed by fixed age-four, including consequences on subsequent RPE.
    V=np.zeros((c.n+1,MAX_AGE+2));delta=np.zeros_like(c.reach,float)
    gamma=.9
    for i in range(c.n-1,0,-1):
        ages=np.arange(1,MAX_AGE+1)
        heavy=c.loss[i,ages,0]+lam+gamma*V[i+1,1]
        cheap=c.loss[i,ages,1]+gamma*V[i+1,ages+1]
        cheap=np.where(c.ok[i,ages],cheap,heavy+.18*lam)
        V[i,ages]=np.where(c.c[i] | (ages>=4),heavy,cheap)
        delta[i,ages]=cheap-heavy
    usable=c.reach & ~c.c[:,None]
    usable[:,:3]=False;usable[:,MAX_AGE:]=False;usable[-9:,:]=False
    return c.X[usable],np.clip(delta[usable],-4,4)


def standardized(x, mean, std):
    x=np.clip((x-mean)/std,-3,3)
    return np.concatenate((np.ones_like(x[...,:1]),x,np.maximum(x,0),x[...,:1]*x[...,1:]),axis=-1)


def fit(pairs, modes):
    pairs = [(xx,y) for xx,y in pairs if len(y)]  # a dense mandatory-write schedule may offer no age-3 choice
    dimension=CLOCK_DIM if modes=='clock' else CLOCK_DIM+9
    x=np.concatenate([xx[:,:dimension] for xx,y in pairs]); y=np.concatenate([y for xx,y in pairs]);weights=np.concatenate([np.full(len(y),1./len(y)/len(pairs)) for xx,y in pairs])
    mean=np.average(x,axis=0,weights=weights); std=np.sqrt(np.average((x-mean)**2,axis=0,weights=weights)).clip(.015,None)
    z=standardized(x,mean,std);w=np.linalg.solve((z.T*weights)@z+ALPHA*np.eye(z.shape[-1]),(z.T*weights)@y)
    return mean,std,w


def scores(c, model):
    mean,std,w=model
    return standardized(c.X[...,:len(mean)],mean,std)@w


def run(c, scores, cfg):
    j=np.zeros(c.n,int);ref=0;fails=0
    for i in range(1,c.n):
        h=i-ref;full=(h>=4)
        if scores is not None and 3<=h<MAX_AGE:
            t=cfg['early'] if h==3 else -cfg['defer']
            full=scores[i,h]>=t
        if c.c[i] or full:ref=i
        elif c.ok[i,h]:j[i]=h
        else:ref=i;fails+=1
    i=np.arange(c.n);rr=(i[:-1],j[:-1],j[1:])
    return np.array([np.sqrt(c.a[i,j].mean()),np.sqrt(c.tr[rr].mean()),np.sqrt(c.rr[rr].mean()),100*np.where(j,c.dep[i,j],0).mean(),(j==0).sum(),fails])


def summ(rows, baseline):
    r=np.stack(rows);b=np.stack(baseline);ratios=r[:,:3]/b[:,:3];dep=r[:,3]-b[:,3]
    return dict(ate=float(ratios[:,0].mean()),tr=float(ratios[:,1].mean()),rot=float(ratios[:,2].mean()),depth=float(dep.mean()),native=float(np.mean(r[:,4]/b[:,4])),cost=float(np.mean((r[:,4]+.18*r[:,5])/(b[:,4]+.18*b[:,5]))),worst_ate=float(max(ratios[:,0])),worst_depth=float(max(dep)))


def grade(v, f):
    terms={'age4.ate':v['ate']-1.025,'fixed.ate':f['ate']-1.035,'age4.tr':v['tr']-1.05,'age4.rot':v['rot']-1.05,'fixed.tr':f['tr']-1.05,'fixed.rot':f['rot']-1.05,'age4.depth':v['depth']-.15,'fixed.depth':f['depth']-.25,'age4.worstATE':v['worst_ate']-1.25,'age4.worstDepth':v['worst_depth']-.85,
          'gain':min(v['native']-.95,max(v['native']-1,v['ate']-.975))}
    fail={k:float(x) for k,x in terms.items() if x>1e-9}
    penalty=sum(fail.values())
    value=v['cost']+.8*v['ate']+.1*(v['rot']+v['tr'])+.25*v['depth']
    return fail, penalty, value


def train():
    cs=[prep(f) for f in trainfiles()]
    seq=[c.name.rsplit('_',1)[0] for c in cs]
    labels=sorted(set(seq));assert len(labels)==6
    fixed=[c.fixed for c in cs];a4=[c.age4 for c in cs]
    rows=[];scores_by={};params={}
    for lam in (.2,.5,1.,1.75,3.):
        pairs=[teacher(c,lam) for c in cs]
        for mode in ['geometry','clock']:
            fits={s:fit([p for p,h in zip(pairs,seq) if h!=s],mode) for s in labels}
            prediction=[scores(c,fits[k]) for c,k in zip(cs,seq)]
            scores_by[lam,mode]=prediction
            params[lam,mode]=fit(pairs,mode)
            for early,defer in itertools.product((.2,.55,1.0,2.,100.), (.05,.25,.60,1.,2.)):
                cfg=dict(lam=lam,early=early,defer=defer)
                vals=[run(c,sc,cfg) for c,sc in zip(cs,prediction)]
                va,vf=summ(vals,a4),summ(vals,fixed);fail,penalty,value=grade(va,vf)
                rows.append(dict(mode=mode,param=cfg,vs_age4=va,vs_fixed=vf,fail=fail,penalty=penalty,value=value))
    best={}
    for mode in ['geometry','clock']:
        best[mode]=min((r for r in rows if r['mode']==mode),key=lambda r:(r['penalty']>0,r['penalty'],r['value']))
    pick=best['geometry']
    cwater=next(r for r in rows if r['mode']=='clock' and r['param']==pick['param'])
    state='discovery_pass' if not pick['fail'] else 'discovery_rejected'
    pcfg=pick['param'];lam=pcfg['lam']
    info=dict(state=state,best=pick,matched_clock_ablation=cwater,independently_selected_clock=best['clock'], passing_geometry=sum(not r['fail'] for r in rows if r['mode']=='geometry'),passing_clock=sum(not r['fail'] for r in rows if r['mode']=='clock'),discovery_age4_vs_fixed=summ(a4,fixed),discovery=[c.name for c in cs])
    for mode in ['geometry','clock']:
        mean,std,w=params[lam,mode]
        np.savez(OUT/f'{mode}.npz',mean=mean,std=std,w=w)
    save(OUT/'discovery_grid.json',rows);save(OUT/'frozen.json',info)
    per=[]
    for i,c in enumerate(cs):
        entry={'clip':c.name,'fixed':c.fixed.tolist(),'age4':c.age4.tolist()}
        for mode in ['geometry','clock']:entry[mode]=run(c,scores_by[lam,mode][i],pcfg).tolist()
        per.append(entry)
    save(OUT/'discovery_oof.json',dict(metric_order=KEYS,rows=per))
    return info


def evaluate(st):
    assert st['state']=='discovery_pass'
    models={}
    for m in ('geometry','clock'):
        z=np.load(OUT/f'{m}.npz');models[m]=tuple(z[k] for k in ('mean','std','w'))
    groups={'old_holdout':sorted(f for f in TABLES.glob('*.npz') if not f.stem.startswith(DISCOVERY)),
            'old_confirm':sorted((OLD/'confirm/pairs').glob('*.npz'))}
    new=sorted((BASE/'geometry_test_pairs').glob('*.npz'))
    if len(new)==3:groups['prospective']=new
    results={};cfg=st['best']['param']
    for group,files in groups.items():
        cs=[prep(f) for f in files];v={m:[run(c,scores(c,model),cfg) for c in cs] for m,model in models.items()};b=[c.age4 for c in cs];ff=[c.fixed for c in cs]
        results[group]=dict(rows=[dict(clip=c.name,age4=c.age4.tolist(),fixed=c.fixed.tolist(),**{m:q[j].tolist() for m,q in v.items()}) for j,c in enumerate(cs)],summary={m:dict(vs_age4=summ(q,b),vs_fixed=summ(q,ff)) for m,q in v.items()})
    save(OUT/'eval.json',dict(keys=KEYS,results=results))


if __name__=='__main__':
    fn=OUT/'frozen.json'
    st=json.loads(fn.read_text()) if fn.exists() else train()
    print(st['state'],st['best'],st['matched_clock_ablation'],flush=True)
    if st['state']=='discovery_pass':evaluate(st)
