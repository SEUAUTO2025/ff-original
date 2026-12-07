"""Freeze a calibrated gain from training-only camera poses; held-out trajectories remain closed-loop.
One edge is shared by a network pose and a geometric transport. Current normalized motion geometry predicts
two bounded correction gains for this edge, with static/metadata/lag/directional controls.
"""
from pathlib import Path
import numpy as np, json,sys
from scipy.spatial.transform import Rotation
from replay import ROOT,OUT,teacher_scale,summarize_pose,mix
def rv(R):return Rotation.from_matrix(R).as_rotvec()
def desc(anchor,native,raw,lag,quality,commit):
    P=np.linalg.solve(anchor,raw);N=np.linalg.solve(anchor,native)
    uv=P[:3,3];nv=N[:3,3];ur=rv(P[:3,:3]);nr=rv(N[:3,:3])
    cos=lambda x,y:np.clip((x@y)/(np.linalg.norm(x)*np.linalg.norm(y)+1.e-8),-1,1)
    def magnitude(a,b):return np.clip(np.log((np.linalg.norm(a)+1.e-4)/(np.linalg.norm(b)+1.e-4)),-3,3)
    return np.array([1,lag/4,quality,float(commit),cos(uv,nv),magnitude(uv,nv),cos(ur,nr),magnitude(ur,nr),abs(ur[1])/(np.linalg.norm(ur)+1.e-6),abs(uv[2])/(np.linalg.norm(uv)+1.e-6)])
def read(p):
    with np.load(p) as z:return {k:z[k] for k in ('native_pose','gt_pose','ok','match_pose','coverage','commit','scene')}
def fit(paths):
    X=[];Y=[]
    for path in paths:
        d=read(path);n=d['native_pose'];gt=d['gt_pose'];sc=teacher_scale(n,gt);anchor=0;last=n[0]
        for i in range(1,len(n)):
            age=i-anchor;ok=d['ok'][i,age];full=d['commit'][i] or age>=4 or not ok
            mp=d['match_pose'][i,age]
            if full and ok:
                # The incoming edge lives in the previous emitted camera's frame, so the relative GT transform requires no world alignment.
                target=last@np.linalg.solve(gt[i-1],gt[i]);target[:3,3]=last[:3,3]+(target[:3,3]-last[:3,3])/sc
                # The training examples are labelled at the incoming boundary, with a fixed causal anchor/history.
                fitT=n[i,:3,3]-mp[:3,3];gtT=target[:3,3]-mp[:3,3]
                fitR=rv(np.linalg.solve(mp[:3,:3],n[i,:3,:3]));gtR=rv(np.linalg.solve(mp[:3,:3],target[:3,:3]))
                gains=[np.clip((a@b)/(a@a+1.e-12),0,1) for a,b in ((fitT,gtT),(fitR,gtR))]
                if np.isfinite(gains).all():X.append(desc(n[anchor],n[i],mp,age,d['coverage'][i,age],d['commit'][i]));Y.append(gains)
            last=n[i] if full else mp
            if full:anchor=i
    X=np.array(X);Y=np.array(Y);mu=X.mean(0);sigma=X.std(0);mu[0]=0;sigma[0]=1;sigma=np.maximum(sigma,.12)
    X=(X-mu)/sigma
    def ridge(x):
        R=.25*len(x)*np.eye(x.shape[1]);R[0,0]=.01
        return np.linalg.solve(x.T@x+R,x.T@Y)
    w=ridge(X)
    return dict(mean=mu.tolist(),std=sigma.tolist(),coef=w.tolist(),static=Y.mean(0).tolist(),n=len(Y))
def main():
    src=ROOT/'outputs';train=sorted((src/'key4_effect_v2/train_pairs').glob('*.npz'));test=sorted((src/'key4_refresh_value/pairs').glob('*.npz'))+sorted((src/'key4_effect_v2/test_pairs').glob('*.npz'))
    model=fit(train);(OUT/'gain_model.json').write_text(json.dumps(model,indent=2))
    w,mu,sd=map(np.array,(model['coef'],model['mean'],model['std']))
    rows=[]
    for f in test:
        data=read(f);n=data['native_pose'];gt=data['gt_pose'];sc=teacher_scale(n,gt)
        for mode in ('raw','half','learn_fixed','current','stale','meta','reversed'):
            poses=[n[0]];anchor=0;xs=np.zeros(len(mu));xs[0]=1
            for i in range(1,len(n)):
                lag=i-anchor;ok=data['ok'][i,lag];full=data['commit'][i] or lag>=4 or not ok
                if ok:
                    m=data['match_pose'][i,lag];p=poses[anchor]@np.linalg.solve(n[anchor],m)
                if full and ok:
                    x=(desc(n[anchor],n[i],m,lag,data['coverage'][i,lag],data['commit'][i])-mu)/sd
                    if mode=='meta':x[4:]=0.
                    if mode=='raw':a=[1,1]
                    elif mode=='half':a=[.5,.5]
                    elif mode=='learn_fixed':a=model['static']
                    else:a=np.clip((xs if mode=='stale' else x)@w,.1,.9)
                    if mode=='reversed':a=1-a
                    tmp=mix(p,n[i],a[1]);tmp[:3,3]=(1-a[0])*p[:3,3]+a[0]*n[i,:3,3]
                    p=tmp;xs=x
                elif full:p=n[i]
                if full:anchor=i
                poses.append(p)
            rows.append(dict(scene=str(data['scene']),clip=f.stem,mode=mode,**summarize_pose(np.array(poses),gt,sc,native_poses=n)))
    import pandas as pd
    df=pd.DataFrame(rows);df.to_csv(OUT/'gains.csv',index=False);keys=['rpe_translation_m','rpe_rotation_deg','ate_local_sim3_m','ate_common_m']
    for m in ('raw','learn_fixed','current','stale','meta','reversed'):
        ratio=df[df['mode']==m].set_index('clip')[keys]/df[df['mode']=='half'].set_index('clip')[keys]
        print(m,len(ratio),np.round(np.exp(np.log(ratio).mean()).values,3))
    print('training',model['n'],model['static'])
if __name__=='__main__':main()
