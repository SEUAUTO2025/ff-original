"""Reference-frame thumbnail from the already computed 512x288 matcher image; no lookahead."""
from pathlib import Path
import numpy as np,sys,csv,json,time
ROOT=Path(__file__).resolve().parents[2]
def thumb_from_gray(gray):
    import cv2
    # int interpolation here matches the archived modelthumb training CPU path exactly.
    return cv2.resize(gray,(32,18),interpolation=cv2.INTER_AREA).astype('float64')/255.
def thumb_from_tensor(x):
    """Exactly tracking.grayscale semantics before CPU AREA pooling; use shared grayscale in live kernel."""
    from tracking import grayscale
    return thumb_from_gray(grayscale(x))
def feature(u,v,prev,age,raw_id,stride,prev_cov):
    diff=u-v
    contrast=(2*np.mean((u-u.mean())*(v-v.mean()))+.0009)/(u.var()+v.var()+.0009)
    return np.array([age/4,min((8-raw_id)%stride,12)/6,float((raw_id-7)%4==0),1-prev_cov if age>1 else 0.,
        abs(diff).mean(),abs(diff-diff.mean()).mean(),1-contrast,np.quantile(abs(diff),.85),abs(prev-v).mean(),abs(u-prev).mean()])
def offline_thumb(im):
    import cv2
    from lingbot_map2.utils.load_fn import cover_resize
    # Emulate load_images then tracking.grayscale float32 RGB -> multiply+round -> uint8 -> CV gray.
    rgb=cover_resize(np.asarray(im.convert('RGB'),dtype=np.float32),(512,288))
    gray=cv2.cvtColor(np.rint((rgb/np.float32(255))*np.float32(255)).astype('uint8'),cv2.COLOR_RGB2GRAY)
    return thumb_from_gray(gray)
def build(f):
    from PIL import Image
    from route import Clip
    c=Clip(f)
    with np.load(f) as z:ds=str(z['dataset']);sc=str(z['scene'])
    paths=json.loads((ROOT/'evaluation/lingbot2_vs_abot_20261130/data'/ds/sc/'manifest.json').read_text())['images'];pix=[]
    for idx in c.i:
        with Image.open(paths[idx]) as im:pix.append(offline_thumb(im))
    c.X=np.zeros((c.n,13,10))
    for i in range(1,c.n):
        for age in range(1,min(i,12)+1):
            cov=c.cov[i-1,age-1] if age>1 and c.ok[i-1,age-1] else 1.
            ftr=feature(pix[i],pix[i-age],pix[i-1],age,int(c.i[i]),c.stride,cov)
            c.X[i,age]=ftr
    c.base=c.run({'family':'fixed'});return c
def main():
    import cv2;cv2.setNumThreads(2)
    from imitate import fit,assess,run,DISCOVERY,TABLES
    from route import decide
    base=ROOT/'outputs/key4_effect_round/imitation';out=ROOT/'outputs/key4_effect_v2';out.mkdir(exist_ok=True,parents=True)
    files=sorted(TABLES.glob('*.npz'));C=[build(f) for f in files if f.stem.startswith(DISCOVERY)]
    with np.load(base/'frozen_fit.npz') as z:orig=[z[k] for k in ('mu','sd','qt','w')]
    old_cut=json.loads((base/'frozen.json').read_text())['threshold']
    # Same grid as the prior round, preserving one independent modelthumb candidate.
    trials=[]
    for lam in [.35,.8,1.5,2.5,4.]:
        p=fit(C,lam)
        for cut in [-.5,-.25,0,.25,.5]:
            a=assess(C,[run(c,p,cut) for c in C])
            v=sum(max(a[k]-v,0.) for k,v in [('ate',1.02),('tr',1.05),('rot',1.05),('depth',.12),('worst_ate',1.15),('worst_depth',.5)])
            trials.append((v,a['native'],lam,cut,a,p))
    v,_,lam,cut,a,p=min(trials,key=lambda x:(x[0],x[1]))
    orig_train=assess(C,[run(c,orig,old_cut) for c in C])
    data=dict(lambda_native=lam,threshold=cut,train_pass=v<=1e-10,train=a,original_train_on_modelthumb=orig_train,
              discovery=[c.name for c in C],input='tracking grayscale -> full 512x288 FOV -> cv2 32x18 AREA/255.',
              selection='refit uses same earlier discovery grid; saved before evaluation outside discovery',original_threshold=old_cut)
    (out/'modelthumb_frozen.json').write_text(json.dumps(data,indent=2));np.savez(out/'modelthumb_params.npz',mu=p[0],sd=p[1],qt=p[2],w=p[3])
    print('Frozen discovery',data,flush=True)
    clock=json.loads((ROOT/'outputs/key4_effect_round/route_selected.json').read_text())['clock_params']
    rows=[];summary={}
    for name,cs in [('discovery',C),('heldout_old',[build(f) for f in files if not f.stem.startswith(DISCOVERY)]),
                    ('fresh_old',[build(f) for f in sorted((base.parent/'confirm/pairs').glob('*.npz'))])]:
        q={}
        for label,vals in [('fixed',[c.base for c in cs]),('clock',[c.run(clock) for c in cs]),
            ('modelthumb_frozen',[run(c,orig,old_cut) for c in cs]),('modelthumb_refit',[run(c,p,cut) for c in cs])]:
            for c,r in zip(cs,vals):rows.append(dict(split=name,clip=c.name,rule=label,ate=r[0],tr=r[1],rot=r[2],depth=r[3],native=int(r[4]),fallback=int(r[5])))
            q[label]=assess(cs,vals)
        summary[name]=q;print(name,q,flush=True)
    with (out/'modelthumb_scores.csv').open('w') as fp:w=csv.DictWriter(fp,rows[0]);w.writeheader();w.writerows(rows)
    (out/'modelthumb_summary.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':
    sys.path.insert(0,str(ROOT/'baseline/lingbot-map-v2'));sys.path.insert(0,str(ROOT/'experiments/key4_effect_round'));main()
