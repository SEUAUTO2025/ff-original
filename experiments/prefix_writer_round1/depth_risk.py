"""Predict depth-transport error with source-only depth boundaries swept by the measured camera motion."""
from depth_observability import ROOT,OUT,w,h,uv
from pathlib import Path
import csv,json
import numpy as np
from scipy.stats import spearmanr

def features(depth,k,p,kt,pt):
    xyz=np.linalg.solve(k,uv)*depth.ravel();T=np.linalg.solve(pt,p);n=T[:3,:3]@xyz+T[:3,3:4];uv1=(kt@n)[:2]/np.maximum(n[2:],1e-5);flow=((uv1-uv[:2])/8).reshape(2,h,w)
    logz=np.log(np.maximum(depth,1.e-6));gy,gx=np.gradient(logz);grad=np.sqrt(gy**2+gx**2);sweep=abs(gx*flow[0]+gy*flow[1]);mag=np.linalg.norm(flow,axis=0)
    return [np.mean(np.minimum(sweep,2.)),np.quantile(sweep,.9),np.mean(np.minimum(grad,.5)),np.quantile(grad,.8),np.mean(np.minimum(mag,20.)),np.mean(grad>.12)]

def main():
    lookup={(s['seq'],int(s['raw']),int(s['lag'])):s for s in csv.DictReader((OUT/'depth_observability.csv').open())};groups=[];F=[];Y=[];age=[]
    for f in sorted((ROOT/'outputs/lingbot_block_geometry/runs/clips/native').glob('*/*/depth_samples.npz')):
        z=np.load(f);d=z['depth'];k=z['intrinsics'];ids=z['ids'];p=np.load(f.parent/'poses.npy');name=json.loads((f.parent/'meta.json').read_text())['sequence']
        for j in range(1,len(ids)):
            for l in (1,2,4,8,12):
                if j<l:continue
                r=lookup.get((name,int(ids[j]),l));
                if not r:continue
                raw=[float(r[x]) for x in ('support','turn','motion','photo')];f0=features(d[j-l],k[j-l],p[j-l],k[j],p[j]);F.append([1-raw[0],np.log1p(l),*raw[1:3],*f0,raw[-1]]);age.append(l);groups.append(name);Y.append(float(r['rel']))
    x=np.array(F);y=np.array(Y);g=np.array(groups);age=np.array(age);results={};data={}
    use=['kitti/00','kitti/09','7scenes/chess_seq-03','7scenes/pumpkin_seq-07','7scenes/redkitchen_seq-03','vbr/diag_train0_processed_aligned'];tr=np.isin(g,use)
    for name,cols in {'coverage':[0],'motion':[0,1,2,3],'surface_only':[0,1,6,7,9],'transport_only':[0,1,4,5],'sweep':[0,1,2,3,4,5,6,7,8,9],'rgb_sweep':list(range(11))}.items():
        v=x[:,cols];m=v[tr].mean(0);sd=v[tr].std(0).clip(.01,None);a=np.clip((v-m)/sd,-5,5);target=np.log1p(100*y);bias=target[tr].mean();ww=np.linalg.solve(a[tr].T@a[tr]/sum(tr)+np.eye(v.shape[1])*.1,a[tr].T@(target[tr]-bias)/sum(tr));pred=a@ww+bias
        data[name]=dict(columns=cols,mean=m.tolist(),sd=sd.tolist(),coef=ww.tolist(),bias=bias,lag4_median=float(np.median(pred[tr&(age==4)])))
        output=[]
        for lh in sorted(set(g[~tr])):
            mask=(g==lh)&(age==4);yy,pp=y[mask],pred[mask];n=len(yy)//2;ix=np.argsort(pp);ratio=(yy[ix[:n]].mean()/yy.mean());output.append(dict(clip=lh,within_lag4_rho=spearmanr(pp,yy).statistic,accepted_half_error_vs_random=ratio))
        results[name]=output
    (OUT/'depth_risk.json').write_text(json.dumps(dict(train=use,design='Offline half-admission ranking using fixed lag4 native residual labels; same source-only 8-pixel samples; ridge fit 6 entire scenes; test 4 entire scenes; no live test GT. Risk omits target native depths. Only subset scores are reported because this is a conditional diagnostic.',models=data,holdout=results),indent=2));
    for name,r in results.items():print(name,round(np.mean([a['within_lag4_rho'] for a in r]),3),round(np.mean([a['accepted_half_error_vs_random'] for a in r]),3),[round(a['within_lag4_rho'],2) for a in r])
if __name__=='__main__':main()
