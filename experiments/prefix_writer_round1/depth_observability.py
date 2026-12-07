"""CPU admission signal check on archived native poses and stereo-free 8-pixel depth samples."""
from pathlib import Path
import csv,json
import numpy as np
from scipy.stats import spearmanr
from scipy.spatial.transform import Rotation
from PIL import Image
import cv2
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/write_value_round1/prefix';h,w=36,64
Y,X=np.mgrid[0:h,0:w];uv=np.stack((X.flatten()*8+4,Y.flatten()*8+4,np.ones(h*w)))

def project(z,k,P,kt,Pt,src_rgb):
    xyz=np.linalg.solve(k,uv)*z.flatten();tr=np.linalg.solve(Pt,P);dst=tr[:3,:3]@xyz+tr[:3,3:4];p=kt@dst
    pix=(p[:2]/np.maximum(1e-6,p[2:])-4)/8;xi,yi=np.floor(pix).astype(int);zz=dst[2]
    zbuf=np.full(w*h,np.inf);srcbuf=np.full(w*h,np.iinfo('int32').max,dtype='int32');ids=np.arange(w*h)
    for dx,dy in ((0,0),(0,1),(1,0),(1,1)):
        xx,yy=xi+dx,yi+dy;wt=(1-abs(xx-pix[0]))*(1-abs(yy-pix[1]));v=(xx>=0)&(xx<w)&(yy>=0)&(yy<h)&(zz>0)&(wt>.02);out=yy[v]*w+xx[v];d=zz[v]
        replace=d<zbuf[out];np.minimum.at(zbuf,out,d);keep=d<=zbuf[out];srcbuf[out[replace]]=np.iinfo('int32').max;np.minimum.at(srcbuf,out[keep],ids[v][keep]);
    ok=np.isfinite(zbuf);srcbuf[~ok]=0
    # Filled depths are measured only on support below. RGB uses the same z-buffer winners.
    return zbuf,ok,src_rgb.reshape(-1,3)[srcbuf],tr

def image(path):
    a=cv2.imread(str(path));a=cv2.cvtColor(a,cv2.COLOR_BGR2RGB);ih,iw=a.shape[:2];scale=max(512/iw,288/ih);a=cv2.resize(a,(round(iw*scale),round(ih*scale)));dy=(a.shape[0]-288)//2;dx=(a.shape[1]-512)//2
    return a[dy+4:dy+288:8,dx+4:dx+512:8].astype(float)/255

def main():
    rows=[]
    for f in sorted((ROOT/'outputs/lingbot_block_geometry/runs/clips/native').glob('*/*/depth_samples.npz')):
        z=np.load(f);d=z['depth'];k=z['intrinsics'];ids=z['ids'];P=np.load(f.parent/'poses.npy');meta=json.loads((f.parent/'meta.json').read_text());m=json.loads(Path(meta['manifest']).read_text());rgb=[image(m['images'][i]) for i in ids]
        for j in range(1,len(ids)):
            for lag in (1,2,4,8,12):
                if j<lag:continue
                i=j-lag;proj,ok,color,T=project(d[i],k[i],P[i],k[j],P[j],rgb[i]);cur=rgb[j].reshape(-1,3);err=abs(cur[ok]-color[ok]).mean(1);truth=d[j].ravel()[ok];est=proj[ok];
                if len(est)<10:continue
                delta=np.log(est/truth);off=np.median(delta);shape=np.mean(abs(np.exp(delta-off)-1));rel=np.mean(abs(est/truth-1));cam=Rotation.from_matrix(T[:3,:3]).magnitude();motion=np.linalg.norm(T[:3,3])/np.median(d[i]);rows.append(dict(seq=meta['sequence'],raw=int(ids[j]),lag=lag,support=float(ok.mean()),photo=err.mean(),photo90=np.quantile(err,.9),turn=cam,motion=motion,shape=shape,rel=rel,scale=off))
    with (OUT/'depth_observability.csv').open('w') as out:
        wri=csv.DictWriter(out,list(rows[0]));wri.writeheader();wri.writerows(rows)
    stats={}
    for g in sorted({r['seq'] for r in rows}):
        group=[r for r in rows if r['seq']==g and r['lag']==4];r=np.array([[1-x['support'],x['photo'],x['turn'],x['motion'],x['rel'],x['shape']] for x in group]);stats[g]=dict(n=len(group),support_mean=1-r[:,0].mean(),depth_pct=100*r[:,4].mean(),shape_pct=100*r[:,5].mean(),support_correlation=spearmanr(r[:,0],r[:,4]).statistic,photo_correlation=spearmanr(r[:,1],r[:,4]).statistic,max_depth_pct_at_support_90=100*np.max(r[r[:,0]<.1,4],initial=0.))
    (OUT/'depth_observability.json').write_text(json.dumps(dict(protocol='Native models are available on both sides; accurate native poses and K are used. Sparse 36x64 native depth samples and RGB, local deterministic z-buffer, metrics restricted to truly covered pixels. Each lag4 correlation is computed within one sequence, fixed age; image overlap on this coarse grid is an approximation and not an online speed or GT estimate.',summary=stats),indent=2,default=lambda a:a.item()));print(len(rows),'rows',len(stats),'sequences',flush=True)
if __name__=='__main__':main()
