"""Can a cheap signal from the arriving reader predict which part of a prior write was needed?
Retrospective one-region intervention. Each target is measured by a true forward, not an additive mask approximation.
"""
from pathlib import Path
import csv,json,sys
import cv2,numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/write_value_round1';CACHE=OUT/'quality';DEST=OUT/'reader'
sys.path.insert(0,str(ROOT/'experiments/write_value_round1'))
from quality import design

def image(path):
    with Image.open(path) as img:a=np.asarray(img.convert('RGB'),dtype='float32')
    h,w=a.shape[:2];k=max(512/w,288/h);nw,nh=round(w*k),round(h*k)
    res=cv2.resize(a,(nw,nh),interpolation=cv2.INTER_AREA)
    y=(nh-288)//2;x=(nw-512)//2
    return res[y:y+288,x:x+512].round().clip(0,255).astype('uint8')

def inputs(file):
    d=json.loads(file.read_text());scene=d['seq'];i=d['frame']
    images=json.loads((ROOT/'evaluation/lingbot2_vs_abot_20261130/data'/scene/'manifest.json').read_text())['images']
    A=image(images[i]);X=np.array(d['features']);qs=[]
    for j in (1,4,8):
        _,C=design(image(images[i+j]),A)
        # Similarity of landmarks in write and reader. Tile statistics indexed in write coordinates.
        f=np.column_stack([C[:,:12],np.exp(-5*C[:,0]),1-C[:,3],np.log1p(C[:,1]),X[:,0]*np.exp(-5*C[:,0]),C[:,4]*np.exp(-5*C[:,0])])
        qs.append(f)
    loss=np.array(d['single'])@np.array([1,4,1]);empty=np.array(d['none'])@np.array([1,4,1])
    y=(empty[:,None]-loss.T)/(empty[:,None]+1.e-3)
    return dict(name=scene,frame=i,x=X,q=np.stack(qs),y=y,loss=loss.T,empty=empty)

def matrix(e,method,shuffle=False):
    x=e['x'];w=np.broadcast_to(x,(3,*x.shape))
    if method=='position':return w[:,:,-8:]
    if method=='write':return w
    q=e['q'];q=np.roll(q,1,axis=0) if shuffle else q
    return np.concatenate([w,q],axis=-1)

def fit(E,method,reg):
    X=np.concatenate([matrix(e,method).reshape(24,-1) for e in E])
    Y=np.concatenate([(e['y']-e['y'].mean(1,keepdims=True)).ravel() for e in E])
    mu=X.mean(0);sd=X.std(0).clip(.02);Z=((X-mu)/sd).clip(-4,4)
    coef=np.linalg.solve(Z.T@Z+reg*len(X)*np.eye(Z.shape[1]), Z.T@Y)
    return mu,sd,coef

def scores(e,model,method,shuffle=False):
    mu,sd,w=model
    return (np.clip((matrix(e,method,shuffle)-mu)/sd,-4,4)@w)
def chosen(e,s):
    g=np.argmax(s,axis=-1);return e['loss'][np.arange(3),g]
def avg_ratio(e,c):
    return np.mean(c/e['loss'].mean(1))
def main():
    cv2.setNumThreads(1)
    train=[inputs(f) for f in sorted((CACHE/'discovery').glob('*/*.json'))]
    assert len(train)==12
    models={};regs={}
    for method in ('position','write','reader'):
        cv={}
        for reg in (.03,.15,.75,3):
            metrics=[]
            for scene in set(e['name'] for e in train):
                mdl=fit([e for e in train if e['name']!=scene],method,reg)
                for e in train:
                    if e['name']==scene:metrics.append(avg_ratio(e,chosen(e,scores(e,mdl,method))))
            cv[reg]=np.mean(metrics)
        regs[method]=min(cv,key=cv.get);models[method]=fit(train,method,regs[method])
    (DEST/'frozen.json').write_text(json.dumps(dict(l2=regs,fit_sequences=sorted(set(e['name'] for e in train)),metric='Mean forward-measured one-tile perturbation loss vs mean of all 8 identical-budget tile choices, per query; 1=uniform random expectation'),indent=2))
    rows=[]
    for f in sorted((CACHE/'unseen').glob('*/*.json')):
        e=inputs(f)
        for method in ('random','position','write','reader','reader_wrong_time','oracle_shared','oracle_reader'):
            if method=='random':v=e['loss'].mean(1)
            elif method=='oracle_shared':v=e['loss'][:,np.argmin((e['loss']/e['loss'].mean(1,keepdims=True)).mean(0))]
            elif method=='oracle_reader':v=e['loss'].min(1)
            else:
                k='reader' if method=='reader_wrong_time' else method
                v=chosen(e,scores(e,models[k],k,method=='reader_wrong_time'))
            rows.append(dict(scene=e['name'],frame=e['frame'],method=method,ratio=avg_ratio(e,v),raw=float(v.mean())))
    with (DEST/'events.csv').open('w') as f:
        wr=csv.DictWriter(f,rows[0]);wr.writeheader();wr.writerows(rows)
    S=sorted(set(r['scene'] for r in rows))
    summary={m:{s:float(np.mean([r['ratio'] for r in rows if r['method']==m and (s=='all' or r['scene']==s)])) for s in [*S,'all']} for m in sorted(set(r['method'] for r in rows))}
    (DEST/'result.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
