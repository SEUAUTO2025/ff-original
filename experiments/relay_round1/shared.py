"""Shared, genuine 3D-anchor tracklets. CPU replay. All LK coordinates are causal."""
import argparse,csv,hashlib,json,sys,time
from pathlib import Path
from functools import lru_cache
import cv2,numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'outputs/write_value_round1';OUT=BASE/'relay'
sys.path.insert(0,str(ROOT/'experiments/write_feedback_round1'))
from collect import rescale,xyz_from
sys.path.insert(0,str(ROOT/'experiments/key4_refresh_value'))
from metrics import teacher_scale
DATA=ROOT/'evaluation/lingbot2_vs_abot_20261130/data'
MODES=('direct','relay','template','velocity')
CASES={'dev':[('kitti/02','confirm/kitti-02/r0/age4')],
'held':[('kitti/07','handoff/live/kitti-07/r0/age4'),('kitti/00','transaction/kitti-00/age4'),
        ('7scenes/fire','handoff/live/7scenes-fire/r0/age4'),('vbr/pincio_train0_processed_aligned','handoff/live/vbr-pincio_train0_processed_aligned/r0/age4')]}
def rangle(R):return np.rad2deg(Rotation.from_matrix(R).magnitude())

class Video:
    def __init__(self,seq,archive):
        with np.load(BASE/(archive+'.npz')) as z:
            self.poses=z['poses'];self.actions=z['actions'];self.D=z['depth'];self.K=z['K'];self.sec=z['sec']
        m=json.loads((DATA/seq/'manifest.json').read_text());self.src=m['images'];self.gt=np.load(m['gt'])[:len(self.poses)]
        self.native_scale=teacher_scale(self.poses,self.gt);self.seq=seq
    @lru_cache(maxsize=45)
    def gray(self,i):return rescale(cv2.imread(self.src[i],cv2.IMREAD_COLOR))
    def anchors(self,spacing=13):
        out=[]
        for i in range(32,len(self.poses)-12):
            if self.actions[i] in ('write','refresh','fallback') and (not out or i-out[-1]>=spacing):
                out.append(i)
        return out
class Anchor:
    def __init__(self,v,i):
        self.i=i;self.im=v.gray(i);self.k=v.K[i].astype(float)
        q=cv2.goodFeaturesToTrack(self.im,600,.01,7,blockSize=5)
        self.xy=q.reshape(-1,2).astype('f') if q is not None else np.empty((0,2),'f')
        self.xyz=xyz_from(v.D[i],self.k,self.xy).astype('f')
        self.grid={}
        for step in [8,4,2]:
            # 36x64 archived depth samples live at pixel offsets 4 mod 8. Subpixel splats
            # give the same four-neighbor weight cutoff as the original full resolution rasterizer.
            yy,xx=np.mgrid[step/2:288:step,step/2:512:step];uv=np.c_[xx.ravel(),yy.ravel()]
            if step==8:d=v.D[i]
            else:
                d=cv2.resize(v.D[i],(512//step,288//step),interpolation=cv2.INTER_LINEAR)
            zz=d.ravel();self.grid[step]=np.c_[(uv-self.k[:2,2])/self.k.diagonal()[:2]*zz[:,None],zz].astype('f')
    def coverage(self,T,step):
        xyz=self.grid[step];pc=xyz@T[:3,:3].T+T[:3,3];pz=pc[:,2];good=(pz>1.e-6)
        uv=(pc[good,:2]/pz[good,None]*self.k.diagonal()[:2]+self.k[:2,2])/step-.5
        wh=np.array([512//step,288//step]);base=np.floor(uv).astype(np.int32);frac=uv-base
        visible=np.zeros((wh[1],wh[0]),np.uint8)
        for dx,dy in [(0,0),(1,0),(0,1),(1,1)]:
            weight=(1-abs(frac[:,0]-dx))*(1-abs(frac[:,1]-dy));x,y=(base+[dx,dy]).T
            ok=(x>=0)&(x<wh[0])&(y>=0)&(y<wh[1])&(weight>.02)
            visible[y[ok],x[ok]]=1
        return float(visible.mean())
def lk(a,b,u,initial=None,small=False):
    if len(u)<1:return np.empty((0,2),'f'),np.zeros(0,bool)
    uv=np.array(u,dtype='f',copy=True,order='C').reshape(-1,1,2)
    seed=None if initial is None else np.array(initial,dtype='f',copy=True,order='C').reshape(-1,1,2)
    end,st,e=cv2.calcOpticalFlowPyrLK(a,b,uv,seed,winSize=(13,13) if small else (21,21),maxLevel=1 if small else 3,
                criteria=(3,12 if small else 18,.02),flags=cv2.OPTFLOW_USE_INITIAL_FLOW if initial is not None else 0)
    if end is None:return np.zeros_like(u),np.zeros(len(u),bool)
    p=end[:,0];valid=(st[:,0]>0)&(e[:,0]<32)&np.isfinite(p).all(1)&(p[:,0]>1)&(p[:,0]<510)&(p[:,1]>1)&(p[:,1]<286)
    return p,valid
def pnp(X,u,K,seed):
    if len(X)<24:return None,0
    cv2.setRNGSeed(seed)
    yes,r,t,ids=cv2.solvePnPRansac(X,u,K,None,iterationsCount=120,reprojectionError=3.,confidence=.995,flags=cv2.SOLVEPNP_AP3P)
    if not yes or ids is None:return None,0
    ix=ids[:,0];count=len(ix)
    if count<max(24,.25*len(X)):return None,count
    cells=(u[ix,0]*4/512).astype(int)+4*(u[ix,1]*3/288).astype(int)
    if len(np.unique(cells))<4:return None,count
    r,t=cv2.solvePnPRefineLM(X[ix],u[ix],K,None,r,t)
    y=cv2.projectPoints(X[ix],r,t,K,None)[0][:,0];R=cv2.Rodrigues(r)[0]
    if not np.isfinite(y).all() or np.median(np.linalg.norm(y-u[ix],axis=1))>1.75 or np.mean((X[ix]@R.T+t[:,0])[:,2]>0)<.95:return None,count
    out=np.eye(4);out[:3,:3]=R;out[:3,3]=t[:,0];return out,count

def trace(v,a,mode,n=12):
    q=a.xy.copy();last=q.copy();older=q.copy();was=np.ones(len(q),bool);previous=a.im
    ids=np.arange(len(q));survive={8:True,4:True};out=[]
    for age in range(1,n+1):
        i=a.i+age;b=v.gray(i);t0=time.perf_counter();cpu0=time.thread_time()
        if mode=='velocity':
            guess=last+np.clip(last-older,-80,80)
            p,ok=lk(a.im,b,q,guess);ids=np.flatnonzero(ok)
            older,last=last.copy(),np.where(ok[:,None],p,last)
            uv=p[ids]
        elif mode=='direct':
            p,ok=lk(a.im,b,q);ids=np.flatnonzero(ok);uv=p[ids]
        else:
            p,ok=lk(previous,b,last)
            ids=ids[ok];uv=p[ok]
            if mode=='template' and age>1:
                p,ok=lk(a.im,b,q[ids],uv,small=True)
                ids=ids[ok];uv=p[ok]
            last=uv.copy()
        assert len(uv)==len(ids)
        T,count=pnp(np.ascontiguousarray(a.xyz[ids]),np.ascontiguousarray(uv),a.k,11283+i*37+a.i)
        elapsed=1000*(time.perf_counter()-t0);cpu=1000*(time.thread_time()-cpu0)
        cv8=cv4=np.nan;te=re=np.nan;cov_ms=0.
        if T is not None:
            s=time.perf_counter();cv8=a.coverage(T,8);cv4=a.coverage(T,4);cov_ms=1000*(time.perf_counter()-s)
            gt=np.linalg.solve(v.gt[i],v.gt[a.i]);te=np.linalg.norm(v.native_scale*T[:3,3]-gt[:3,3]);re=rangle(gt[:3,:3].T@T[:3,:3])
        for step,coverage in [(8,cv8),(4,cv4)]:survive[step]&=bool(T is not None and coverage>=.8)
        r=dict(scene=v.seq,anchor=a.i,frame=i,age=age,mode=mode,initial=len(q),points=len(ids),inliers=count,pnp=int(T is not None),coverage36=cv8,coverage72=cv4,
               accepted36=int(cv8>=.8),accepted72=int(cv4>=.8),alive36=int(survive[8]),alive72=int(survive[4]),translation_m=te,rotation_deg=re,lk_pnp_wall_ms=elapsed,lk_pnp_cpu_ms=cpu,coarse_splats_ms=cov_ms)
        if T is not None:r['T']=T
        previous=b
        yield r
def compact(row):return {k:v for k,v in row.items() if k!='T'}
def save(file,rows):
    with file.open('w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def run(split):
    if split=='held':
        x=json.loads((OUT/'locked.json').read_text());assert x['hash']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rows=[];stats={}
    for seq,src in CASES[split]:
        v=Video(seq,src);refs=v.anchors();valid=np.arange(len(v.sec))>=32
        native=(v.actions=='refresh')&valid
        if native.sum()<5:native=(v.actions=='write')&valid
        stats[seq]=dict(windows=len(refs),raw_frames=len(v.sec),full_ms=float(np.median(v.sec[native])*1000),
                        source_scale=v.native_scale,full_latency_samples=int(native.sum()),anchor_ids=refs)
        for j,start in enumerate(refs):
            a=Anchor(v,start)
            # Round-robin order to balance CPU frequency, cache, and reproducible RANSAC seed across arms.
            for m in MODES[j%4:]+MODES[:j%4]:
                rows.extend(compact(r) for r in trace(v,a,m))
        print(seq,len(refs),flush=True)
    save(OUT/(split+'.csv'),rows);(OUT/(split+'.json')).write_text(json.dumps(stats,indent=2))
def actual():
    v=Video('kitti/02','confirm/kitti-02/r0/8-stock');rows=[];last=7
    for t in range(8,len(v.sec)):
        if v.actions[t] not in ('match','fallback'):
            last=t;continue
        if t==last+1:
            a=Anchor(v,last);gen=trace(v,a,'direct',min(12,len(v.sec)-1-last))
        row=next(gen);assert row['frame']==t
        if row.get('T') is not None:row['coverage144']=a.coverage(row['T'],2)
        else:row['coverage144']=np.nan
        row['actual']=v.actions[t]
        # Native run gives exact emitted transform for an actual accepted match even when
        # coarse PnP differs. Isolate visibility-grid approximation from pose-estimation differences.
        row['accepted_transform_cover']=a.coverage(np.linalg.solve(v.poses[t],v.poses[last]),2) if row['actual']=='match' else np.nan
        if t>=32:rows.append(compact(row))
        if v.actions[t]=='fallback':last=t
    save(OUT/'recorded02.csv',rows)
    print('actual',len(rows),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=['dev','held','actual']);x=p.parse_args();cv2.setNumThreads(1)
    if x.split=='actual':actual()
    else:run(x.split)
