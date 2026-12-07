"""Recover a single donor depth multiplier from real RGB tracks and known native camera translation."""
from pathlib import Path
import csv,json,sys
import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt
from depth_observability import ROOT,OUT,project,h,w
sys.path.insert(0,str(ROOT/'experiments/key4_refresh_value'));from metrics import teacher_scale
sys.path.insert(0,str(ROOT/'evaluation/lingbot2_vs_abot_20261130'));from score import registered_depth
GRID=np.unique(np.r_[1.,np.geomspace(.8,1.25,25)]);TRAIN={'kitti/00','kitti/09','7scenes/chess_seq-03','7scenes/pumpkin_seq-07','7scenes/redkitchen_seq-03','vbr/diag_train0_processed_aligned'}

def image(path):
    a=cv2.imread(str(path)).astype(np.float32);ih,iw=a.shape[:2];scale=max(512/iw,288/ih);a=cv2.resize(a,(round(iw*scale),round(ih*scale)),interpolation=cv2.INTER_AREA);dy=(a.shape[0]-288)//2;dx=(a.shape[1]-512)//2;a=np.rint(a[dy:dy+288,dx:dx+512]).astype(np.uint8);return cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)

def estimate(old,cur,d,k,T,P):
    x=cv2.goodFeaturesToTrack(old,650,.008,5);meta={}
    if x is None:return 1.,meta
    lk=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,24,.02));y,ok,e=cv2.calcOpticalFlowPyrLK(old,cur,x,None,**lk);back,b,ee=cv2.calcOpticalFlowPyrLK(cur,old,y,None,**lk)
    x=x.reshape(-1,2);y=y.reshape(-1,2);valid=(ok.ravel()>0)&(b.ravel()>0)&(np.linalg.norm(x-back.reshape(-1,2),axis=1)<.8)&(e.ravel()<30)&(y[:,0]>4)&(y[:,0]<507)&(y[:,1]>4)&(y[:,1]<283)
    maps=[((x[:,i]-4)/8).astype(np.float32)[:,None] for i in (0,1)];sample=lambda z:cv2.remap(z,*maps,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).ravel();dep=sample(d);log=np.log(np.maximum(d,1e-8));slope=sample(cv2.dilate(log,np.ones((3,3),np.uint8))-cv2.erode(log,np.ones((3,3),np.uint8)));valid&=(slope<.35)&(dep>0)
    x,y,dep=x[valid],y[valid],dep[valid];meta['tracks']=len(dep)
    if len(x)<24:return 1.,meta
    ray=np.c_[(x[:,0]-k[0,2])/k[0,0],(x[:,1]-k[1,2])/k[1,1],np.ones(len(x))];q=(ray*dep[:,None])@T[:3,:3].T;t=T[:3,3];tar=(y-P[:2,2])/np.diag(P)[:2];a=t[:2]-tar*t[2];b=tar*q[:,2:3]-q[:,:2];wgt=np.diag(P)[:2]/np.maximum(q[:,2:3]+t[2],1e-6);a=a*wgt;b=b*wgt
    leverage=np.linalg.norm(a,axis=1);enough=leverage>.75;meta['parallax_px']=float(np.median(leverage));
    if enough.sum()<24 or meta['parallax_px']<.8:return 1.,meta
    a,b,x=a[enough],b[enough],x[enough];ids=((x[:,0]//48+x[:,1]//36).astype(int)%2)==0
    def solve(a,b):
        beta=1.
        for _ in range(5):
            err=np.linalg.norm(beta*a-b,axis=1);weight=1./np.maximum(1.,err/.9);beta=np.clip(np.sum(weight[:,None]*a*b)/max(np.sum(weight[:,None]*a*a),1e-8),.8,1.25)
        return beta
    if min(ids.sum(),(~ids).sum())<9:return 1.,meta
    b1=solve(a[ids],b[ids]);err0=np.linalg.norm(a[~ids]-b[~ids],axis=1);err1=np.linalg.norm(b1*a[~ids]-b[~ids],axis=1);meta['gain']=float(1-np.mean(np.minimum(err1,10))/max(np.mean(np.minimum(err0,10)),1e-7));
    if meta['gain']<=.015:return 1.,meta
    alpha=float(1/solve(a,b));meta['accept']=True;return alpha,meta

def render(d,k,p,kt,pt,alpha):
    blank=np.zeros((h,w,3),np.uint8);z,ok,_,_=project(d*alpha,k,p,kt,pt,blank);z=z.reshape(h,w);ok=ok.reshape(h,w);z=z[tuple(distance_transform_edt(~ok,return_distances=False,return_indices=True))];return z,ok

def main():
    cv2.setNumThreads(1);rows=[];scenes=[];worst=[]
    for path in sorted((ROOT/'outputs/lingbot_block_geometry/runs/clips/native').glob('*/*/depth_samples.npz')):
        z=np.load(path);d=z['depth'];ks=z['intrinsics'];ids=z['ids'];P=np.load(path.parent/'poses.npy');meta=json.loads((path.parent/'meta.json').read_text());name=meta['sequence'];m=json.loads(Path(meta['manifest']).read_text());imgs=[image(m['images'][i]) for i in ids];g=np.load(m['gt'])[ids];scale=teacher_scale(P,g);old_alpha=1.;rlist=[]
        for j in range(4,len(d),2):
            i=j-4;T=np.linalg.solve(P[j],P[i]);alpha,inf=estimate(imgs[i],imgs[j],d[i],ks[i],T,ks[j]);cur=d[j]
            z0,valid=render(d[i],ks[i],P[i],ks[j],P[j],1.);results={};cost=[]
            for aa in GRID:
                pred,ok=render(d[i],ks[i],P[i],ks[j],P[j],aa);cost.append(float(np.mean(np.abs(pred/cur-1))))
            best=int(np.argmin(cost));oracle=GRID[best];bestcost=cost[best]
            for aa in np.linspace(GRID[max(0,best-1)],GRID[min(len(GRID)-1,best+1)],15):
                pred,_=render(d[i],ks[i],P[i],ks[j],P[j],aa);score=float(np.mean(np.abs(pred/cur-1))); 
                if score<bestcost:bestcost=score;oracle=aa
            ratio=(z0/cur).ravel(); ix=np.argsort(1/ratio);cw=np.cumsum(ratio[ix]);output_oracle=float((1/ratio[ix])[np.searchsorted(cw,cw[-1]/2)]);gt=None
            if name.startswith('7scenes/'):
                im=Path(m['images'][ids[j]]);gt=registered_depth(im.with_name(im.name.replace('.color.png','.depth.png')));yy,xx=np.mgrid[4:288:8,4:512:8];gx=np.rint((xx+.5)/.8-.5).astype(int);gy=np.rint((yy+48+.5)/.8-.5).astype(int);gt=gt[gy,gx]
            rlist.append(dict(seq=name,raw=int(ids[j]),alpha=alpha,prev=old_alpha,oracle=oracle,output_oracle=output_oracle,fit=inf,grid=cost,k0=i,k1=j,gt=gt));old_alpha=alpha
        scenes.append((name,d,ks,P,scale,rlist));print('SCALE_SCENE',name,len(rlist),flush=True)
    pooled=np.mean([np.mean([r['grid'] for r in rs],0) for n,_,_,_,_,rs in scenes if n in TRAIN],0);fixed=float(GRID[np.argmin(pooled)])
    for name,d,ks,P,scale,rs in scenes:
        for r in rs:
            i,j=r['k0'],r['k1'];cur=d[j];preds={key:render(d[i],ks[i],P[i],ks[j],P[j],a) for key,a in [('base',1),('learned',r['alpha']),('prev',r['prev']),('fixed',fixed),('oracle',r['oracle'])]};preds['output_oracle']=(preds['base'][0]*r['output_oracle'],preds['base'][1]);common=np.logical_and.reduce([o[1] for o in preds.values()]);gt=r['gt'];out={}
            for pol,(pd,ok) in preds.items():
                err=np.abs(pd/cur-1);q=dict(common_pct=100*float(err[common].mean()),dense_pct=100*float(err.mean()),support=float(ok.mean()),new_pct=100*float(err[~common].mean()) if (~common).any() else None)
                if gt is not None:
                    native=(gt>0)&np.isfinite(gt);ge=np.abs(scale*pd/np.maximum(gt,1e-7)-1)
                    q.update(gt_dense_pct=100*float(ge[native].mean()),gt_common_pct=100*float(ge[native&common].mean()))
                out[pol]=q
            rows.append(dict(seq=name,raw=r['raw'],alpha=r['alpha'],prev=r['prev'],oracle=r['oracle'],fit=r['fit'],common=float(common.mean()),out=out))
    summaries={}
    for seq in sorted({r['seq'] for r in rows}):
        rr=[r for r in rows if r['seq']==seq];pol={p:{k:np.mean([r['out'][p][k] for r in rr if r['out'][p][k] is not None]) for k in rr[0]['out'][p]} for p in rr[0]['out']}
        summaries[seq]=dict(accept=sum(r['fit'].get('accept',False) for r in rr),n=len(rr),mean_abs_change=np.mean([abs(r['alpha']-1) for r in rr]),scores=pol)
    (OUT/'scale_observe.json').write_text(json.dumps(dict(fixed=fixed,train=sorted(TRAIN),lag=4,n=len(rows),summary=summaries,rows=rows,protocol='Donor native depth multiplied before 3D reprojection. Sparse 36x64 z-buffer plus nearest covered fill used identically for both all-pixel and common-support evaluation; registered 7Scenes measured at corresponding locations with independently aligned shared native pose scale. Oracle chooses global depth scalar separately per target against present native depth, not sensor GT. LK uses full-resolution actual grayscale, forward/backward check, source depth smoothness, calibrated native R/T/K, robust one-variable fit and validation on disjoint spatial checkerboard of tracked points. Whole-sequence train-only best fixed multiplier and immediately preceding estimated multiplier included. No target depth/GT fed to fitted estimator.'),indent=2));
    for seq,s in summaries.items():print(seq,s['accept'],*[round(s['scores'][p]['common_pct'],3) for p in ('base','learned','prev','fixed','oracle')],flush=True)
if __name__=='__main__':main()
