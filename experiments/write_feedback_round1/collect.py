"""Read-only CPU audit of archived neural readouts and causal image-track discrepancies."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'outputs/write_value_round1';OUT=BASE/'write_feedback'
DATA=ROOT/'evaluation/lingbot2_vs_abot_20261130/data'
sys.path.insert(0,str(ROOT/'experiments/key4_refresh_value'))
from metrics import teacher_scale
CASES={
 'fit':[('motion/discovery','kitti/06'),('motion/discovery','7scenes/stairs'),('transaction','vbr/diag_train0_processed_aligned')],
 'held':[('motion/test','kitti/03'),('motion/test','7scenes/office'),('transaction','kitti/00'),('transaction','vbr/colosseo_train0_processed_aligned'),('transaction','vbr/pincio_train0_processed_aligned'),('motion/discovery','vbr/ciampino_train1_processed_aligned')],
 'secondary':[('bracket/test','kitti/10'),('bracket/test','7scenes/pumpkin'),('bracket/test','vbr/campus_train1_processed_aligned')]}
FULL={'write','refresh','fallback','failed_cheap_native'}
FIELDS=['innovation','res_translation','res_rotation','photo_flow','motion_translation','motion_rotation','pnp_noise','support','dt','read_write']

def ang(r):return np.rad2deg(Rotation.from_matrix(r).magnitude())
def projected(xyz,pose,K):
    pc=xyz@pose[:3,:3].T+pose[:3,3];z=pc[:,2]
    return pc[:,:2]/np.maximum(z[:,None],1.e-6)*K.diagonal()[:2]+K[:2,2],z

def rescale(rgb):
    h,w=rgb.shape[:2];s=max(512/w,288/h);rw=round(w*s);rh=round(h*s)
    resized=cv2.resize(rgb,(rw,rh),interpolation=cv2.INTER_AREA);x=(rw-512)//2;y=(rh-288)//2
    return cv2.cvtColor(resized[y:y+288,x:x+512],cv2.COLOR_BGR2GRAY)

def xyz_from(depth,K,uv):
    ij=np.clip(np.floor(uv/8).astype(int),[0,0],[63,35])
    z=depth[ij[:,1],ij[:,0]]
    return np.c_[(uv-K[:2,2])/K.diagonal()[:2]*z[:,None],z]

class Evidence:
    def __init__(self,m):
        self.img=m['images']
    @lru_cache(maxsize=12)
    def gray(self,i):
        image=cv2.imread(self.img[i],cv2.IMREAD_COLOR)
        assert image is not None,self.img[i]
        return rescale(image)
    @lru_cache(maxsize=24)
    def matches(self,a,r):
        im=self.gray(a);cur=self.gray(r)
        corners=cv2.goodFeaturesToTrack(im,maxCorners=600,qualityLevel=.01,minDistance=7,blockSize=5)
        if corners is None or len(corners)<24:return None
        ends,st,e=cv2.calcOpticalFlowPyrLK(im,cur,corners,None,winSize=(21,21),maxLevel=3,criteria=(3,18,.02))
        if ends is None:return None
        p=ends[:,0,:];good=(st[:,0]>0)&(e[:,0]<32)&np.isfinite(p).all(1)&(p[:,0]>1)&(p[:,0]<510)&(p[:,1]>1)&(p[:,1]<286)
        if good.sum()<24:return None
        return corners[:,0,:][good],p[good]
    def signature(self,d,a,r):
        points=self.matches(a,r)
        if points is None:return None
        u,v=points;K=d['K'][r];source=xyz_from(d['depth'][a],d['K'][a],u)
        cv2.setRNGSeed(38913+a*37+r)
        ok,rot,tr,idx=cv2.solvePnPRansac(source,v,K,None,iterationsCount=120,reprojectionError=3.,confidence=.995,flags=cv2.SOLVEPNP_AP3P)
        if not ok or idx is None:return None
        k=idx[:,0];cells=(v[k,0]*4/512).astype(int)+4*(v[k,1]*3/288).astype(int)
        if len(k)<max(24,.25*len(u)) or len(np.unique(cells))<4:return None
        rot,tr=cv2.solvePnPRefineLM(source[k],v[k],K,None,rot,tr);p=np.eye(4)
        p[:3,:3]=cv2.Rodrigues(rot)[0];p[:3,3]=tr[:,0]
        nn=np.linalg.solve(d['poses'][r],d['poses'][a])
        up,z=projected(source[k],p,K);un,zn=projected(source[k],nn,K)
        ok=(z>0)&(zn>0)
        if ok.mean()<.95:return None
        def dist(x,y):return np.median(np.linalg.norm(x[ok]-y[ok],axis=1))
        pnp_err=dist(up,v[k])
        if pnp_err>1.75:return None
        delta=np.linalg.solve(p,nn);zmed=np.median(source[k,2])
        return dict(innovation=dist(un,up),res_translation=np.linalg.norm(delta[:3,3])/zmed,
             res_rotation=ang(delta[:3,:3]),photo_flow=dist(v[k],u[k]),motion_translation=np.linalg.norm(p[:3,3])/zmed,
             motion_rotation=ang(p[:3,:3]),pnp_noise=pnp_err,support=len(k)/len(u),dt=r-a,read_write=int(d['actions'][r]=='write'))

def earlier_inputs(evidence,d):
    old=7;prev=None;ema=None;ans={}
    for i in range(8,len(d['actions'])):
        if d['actions'][i] not in FULL|{'cheap'}:continue
        if d['actions'][i] in FULL:
            val=evidence.signature(d,old,i)
            if val is not None:
                ans[i]=dict(now=val,old=prev,ema=ema)
                prev=val;ema=val if ema is None else {k:.75*ema[k]+.25*v for k,v in val.items()}
        old=i
    return ans

def errors(c,n,r,u):
    K0=n['K'][r];K1=n['K'][u];d=n['depth'][r]
    yy,xx=np.mgrid[12:288:24,12:512:24];uv=np.stack([xx.ravel(),yy.ravel()],axis=1)
    cloud=xyz_from(d,K0,uv)
    nc=np.linalg.solve(c['poses'][u],c['poses'][r]);nt=np.linalg.solve(n['poses'][u],n['poses'][r])
    uc,zc=projected(cloud,nc,K1);un,zn=projected(cloud,nt,K1)
    good=(zc>0)&(zn>0)&(un[:,0]>=0)&(un[:,0]<512)&(un[:,1]>=0)&(un[:,1]<288)
    if good.sum()<20:return None
    delta=np.linalg.solve(nt,nc)
    return np.median(np.linalg.norm(uc[good]-un[good],axis=1)),np.linalg.norm(delta[:3,3])/np.median(d),ang(delta[:3,:3])

def calc(group,scene,split):
    folder=BASE/group/scene.replace('/','-')
    mode='nospatial' if group.startswith('bracket') else 'clock'
    m=json.loads((DATA/scene/'manifest.json').read_text());raw=[]
    def get(k):
        with np.load(folder/(k+'.npz')) as out:
            return {x:out[x].astype('float64') if x in ('poses','K') else out[x] for x in ['poses','depth','K','actions']}
    c=get(mode);n=get('native_matched');f=get('age4');N=len(c['poses'])
    assert N==len(n['poses'])==len(f['poses'])
    gt=np.load(m['gt'])[:N];scale=teacher_scale(f['poses'],gt)
    evidence=Evidence(m)
    signatures={k:earlier_inputs(evidence,d) for k,d in [('clock',c),('native',n),('age4',f)]}
    counts=dict(total=0,common_read=0,all_same_action=0,feature=0,noprev=0,single_fork=0)
    marks=np.arange(N)
    cheap_c=np.flatnonzero(c['actions']=='cheap')
    for j in cheap_c:
        counts['total']+=1
        if n['actions'][j]!='cheap' or f['actions'][j]!='write':continue
        before=marks[(marks<j)&np.isin(c['actions'],list(FULL))]
        after=marks[(marks>j)&np.isin(c['actions'],list(FULL))]
        if not len(before) or not len(after):continue
        r=int(before[-1]);u=int(after[0])
        if not (r>=8 and u<N and r<j<u) or np.any((cheap_c>r)&(cheap_c<j)) or np.any((cheap_c>j)&(cheap_c<u)):continue
        if any(d['actions'][r] not in FULL or d['actions'][u] not in FULL for d in (n,f)):continue
        counts['common_read']+=1
        exact=bool(c['actions'][r]==n['actions'][r] and c['actions'][u]==n['actions'][u] and f['actions'][r]==c['actions'][r] and f['actions'][u]==c['actions'][u] and np.array_equal(c['actions'][r+1:u],n['actions'][r+1:u]))
        counts['all_same_action']+=int(exact)
        common_pre=bool((np.abs(c['poses'][:j]-n['poses'][:j])).max()<1.e-5 and
            (np.abs(c['depth'][:j]-n['depth'][:j])).max()<1.e-4 and not np.any(cheap_c<j))
        counts['single_fork']+=int(common_pre)
        current=signatures['clock'].get(r)
        if current is None:continue
        counts['feature']+=1
        if current['old'] is None or current['ema'] is None:counts['noprev']+=1
        e=errors(c,n,r,u)
        if e is None:continue
        gtR=np.linalg.solve(gt[r],gt[u]);G=[]
        if not np.isfinite(gtR).all():continue
        for d in (c,n):
            p=np.linalg.solve(d['poses'][r],d['poses'][u])
            G.append((np.linalg.norm(p[:3,3]*scale-gtR[:3,3]),ang(gtR[:3,:3].T@p[:3,:3])))
        local=lambda t:100*np.median(abs(c['depth'][t]-n['depth'][t])/np.maximum(n['depth'][t],1.e-6))
        row=dict(split=split,scene=scene,mode=mode,frame=j,preceding_read=r,following_read=u,exact=int(exact),identical_start=int(common_pre),delta_px=e[0],delta_t=e[1],delta_r=e[2],gt_trans_extra=G[0][0]-G[1][0],gt_rot_extra=G[0][1]-G[1][1],depth_growth=local(u)-local(r),depth_next=local(u),spacing_before=j-r,spacing_after=u-j,native_time=r)
        for key in ('now','old','ema'):
            val=current[key]
            for k in FIELDS:row[key+'_'+k]=val[k] if val else np.nan
        for key in ('age4','native'):
            val=signatures[key].get(r)
            for k in FIELDS:row[key+'_'+k]=val['now'][k] if val else np.nan
        raw.append(row)
    print(split,scene,counts,len(raw),flush=True)
    return raw,counts

def main():
    p=argparse.ArgumentParser();p.add_argument('split',choices=list(CASES));a=p.parse_args();cv2.setNumThreads(1)
    if a.split!='fit':assert (OUT/'locked.json').exists()
    rows=[];audit={}
    for group,scene in CASES[a.split]:
        found,info=calc(group,scene,a.split);rows+=found;audit[scene]=info
    if rows:
        with (OUT/(a.split+'.csv')).open('w') as f:
            w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    (OUT/(a.split+'_counts.json')).write_text(json.dumps(audit,indent=2))
if __name__=='__main__':main()
