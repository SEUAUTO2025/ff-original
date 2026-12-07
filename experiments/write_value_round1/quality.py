"""Fixed-budget intervention on the spatial cache written by a frozen causal reconstructor."""
from pathlib import Path
import json, math
import cv2
import numpy as np
import torch
from lingbot_map2.aggregator.stream import Stream
from lingbot_map2.utils.load_fn import uniform_keyframe_ids

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/write_value_round1/quality'
DATA=ROOT/'evaluation/lingbot2_vs_abot_20261130/data'
TRAIN=('kitti/09','7scenes/chess','vbr/diag_train0_processed_aligned')
TEST=('kitti/08','7scenes/office','vbr/colosseo_train0_processed_aligned')
OFFSETS=(1,4,8)
GROUPS=(np.indices((18,32))[0]//9*4+np.indices((18,32))[1]//8).ravel()
assert np.all(np.bincount(GROUPS)==72)
def put(path, obj):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(path)
def rgb(frame):
    return np.ascontiguousarray((frame[0,-1].permute(1,2,0).cpu().numpy()*255).round().astype(np.uint8))
class Frames:
    def __init__(self,model,seq):
        self.model=model
        self.meta=json.loads((DATA/seq/'manifest.json').read_text())
        self.images=self.meta['images']
        self.writes=uniform_keyframe_ids(len(self.images),prefix=8)
        self.cache={}
    def get(self,i):
        if i not in self.cache:
            self.cache[i]=self.model.prepare(self.images[i])
        return self.cache[i].to(self.model.device)
    def stream(self,first):
        s=Stream(self.model,output_device='cuda')
        self.model._stream=s
        for i in self.writes:
            if i>=first:break
            s.online(self.get(i),persistent=True)
        return s
def response(p):
    return p['poses_c2w'][-1].reshape(4,4).float().cpu().numpy().copy(),p['depth'][-1].reshape(288,512)[2::4,2::4].float().cpu().numpy().copy()
def differences(out,truth):
    pp,dd=out; P,D=truth
    R=pp[:3,:3].T@P[:3,:3]
    skew=np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]])
    return np.array([100*np.mean(abs(dd-D)/D.clip(1e-5)),np.rad2deg(np.arctan2(np.linalg.norm(skew),np.trace(R)-1)),100*np.linalg.norm(pp[:3,3]-P[:3,3])/np.median(D).clip(1e-5)])
def sequence_loss(diff):
    # Percent depth difference, degrees of rotation and depth-normalized translation.
    return float(np.mean(np.asarray(diff)@np.array([1.,4.,1.])))
def design(prev,cur):
    old=cv2.resize(cv2.cvtColor(prev,cv2.COLOR_RGB2GRAY),(128,72),interpolation=cv2.INTER_AREA)
    new=cv2.resize(cv2.cvtColor(cur,cv2.COLOR_RGB2GRAY),(128,72),interpolation=cv2.INTER_AREA)
    def flow(a,b):
        return cv2.calcOpticalFlowFarneback(a,b,None,.5,3,9,3,5,1.2,0)
    back=flow(new,old); forward=flow(old,new)
    y,x=np.mgrid[:72,:128].astype(np.float32);u=x+back[:,:,0];v=y+back[:,:,1]
    def rem(a):return cv2.remap(a,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    pix=(np.abs(new.astype(float)-rem(old))/255)
    fb=np.linalg.norm(back+rem(forward),axis=-1)
    mag=np.linalg.norm(back,axis=-1)
    outside=((u<0)|(u>127)|(v<0)|(v>71)).astype(float)
    grad=np.hypot(cv2.Sobel(new,cv2.CV_32F,1,0),cv2.Sobel(new,cv2.CV_32F,0,1))/255
    rough=np.hypot(cv2.Sobel(back[:,:,0],cv2.CV_32F,1,0),cv2.Sobel(back[:,:,1],cv2.CV_32F,0,1))
    maps=[pix,fb,mag,outside,grad,rough]
    X=[]
    for g in range(8):
        sl=np.s_[g//4*36:g//4*36+36,g%4*32:g%4*32+32]
        vals=np.array([m[sl].mean() for m in maps]+[np.quantile(m[sl],.85) for m in maps])
        X.append(np.r_[vals, np.eye(8)[g]])
    X=np.array(X)
    # Identical causal warp proposal for every compared selection policy.
    xx,yy=np.meshgrid(np.arange(32)*4+2,np.arange(18)*4+2)
    ox=np.clip(np.floor(u[yy,xx]/4),0,31).astype(int)
    oy=np.clip(np.floor(v[yy,xx]/4),0,17).astype(int)
    return (oy*32+ox).ravel(), X
class Write:
    def __init__(self,s,mapping):
        c=s._paged;t=c.count-1;pg=dict(c.active)
        self.pools=c.pool;self.page=pg[t];dev=s.model.device
        idx=torch.as_tensor(mapping,device=dev)
        def phase(i):
            return s.model._native.aggregator.rope3d(1,18,32,5,device=dev,f_start=i,f_end=i+1).reshape(581,-1)[5:]
        ratio=(phase(t)*phase(t-1)[idx].conj())[:,None,:]
        self.true=[];self.copied=[]
        for pool in c.pool:
            old=pool[pg[t-1]][:,idx].clone()
            z=torch.view_as_complex(old[0].float().reshape(576,16,-1,2))*ratio
            old[0]=torch.view_as_real(z).flatten(-2)
            self.true.append(pool[self.page].clone());self.copied.append(old)
        self.group=torch.as_tensor(GROUPS,device=dev)
    def set(self,selected):
        mask=torch.as_tensor(np.isin(GROUPS,selected),device=self.group.device).reshape(1,576,1,1)
        for pool,prior,fresh in zip(self.pools,self.copied,self.true):
            torch.where(mask,fresh,prior,out=pool[self.page])
    def restore(self):
        for pool,table in zip(self.pools,self.true):pool[self.page].copy_(table)
def probe(s,F,idx):
    return [response(s.online(F.get(idx+h),persistent=False)) for h in OFFSETS]
def chosen(X, name, model=None, label=None, seed=0):
    if name.startswith('random'):
        return np.sort(np.random.default_rng(seed+int(name[-1])*8147).choice(8,2,replace=False))
    if name=='uniform':return np.array([0,6] if seed%2 else [2,4])
    if name=='flow_error':
        # Forward-backward inconsistency, out-of-bounds and photometric residual.
        val=X[:,1]/(1+X[:,1])+X[:,3]+2*X[:,0]
    elif name=='position':val=model['pos']
    elif name=='future':val=X_to_score(X,model)
    elif name=='single_tile_oracle':val=label
    else:raise KeyError(name)
    return np.argsort(-np.asarray(val),kind='stable')[:2]
def X_to_score(X,model):
    V=np.clip((X-np.asarray(model['mu']))/np.asarray(model['sd']),-4,4)
    return V@np.asarray(model['w'])
def fit(files):
    E=[json.loads(x.read_text()) for x in files]
    X=np.concatenate([e['features'] for e in E]); Y=np.array([e['label'] for e in E]);Y-=Y.mean(1,keepdims=True)
    mu=X.mean(0);sd=X.std(0).clip(.02);z=np.clip((X-mu)/sd,-4,4)
    return dict(mu=mu.tolist(),sd=sd.tolist(),w=np.linalg.solve(z.T@z+0.15*len(z)*np.eye(z.shape[1]),z.T@Y.ravel()).tolist(),pos=Y.mean(0).tolist())
POL=('random0','random1','random2','uniform','flow_error','position','future','single_tile_oracle')
def study_one(m,seq,split,est):
    F=Frames(m,seq);p=OUT/split/seq.replace('/','-');p.mkdir(parents=True,exist_ok=True)
    # Four fully independent original scheduled write events, exact preceding uniform history.
    events=[min(i for i in F.writes if i>=x) for x in (55,127,207,287)]
    if all((p/f'{i}.json').is_file() for i in events):return
    s=F.stream(events[0]);last=None
    try:
        for i in [v for v in F.writes if events[0]<=v<=events[-1]]:
            s.online(F.get(i),persistent=True)
            if i not in events:continue
            file=p/f'{i}.json'
            if file.exists():continue
            index=F.writes.index(i);idx,X=design(rgb(F.get(F.writes[index-1])),rgb(F.get(i)))
            ref=probe(s,F,i);w=Write(s,idx)
            def do(groups):
                w.set(groups)
                return np.array([differences(a,b) for a,b in zip(probe(s,F,i),ref)])
            worst=do([]); loss=sequence_loss(worst)
            single=[do([g]) for g in range(8)]
            y=np.array([(loss-sequence_loss(a))/(loss+.001) for a in single])
            records={}
            if est is not None:
                for name in POL:
                    selected=chosen(X,name,est,y,seed=i)
                    dd=do(selected)
                    records[name]=dict(selected=selected.tolist(),diff=dd.tolist(),loss=sequence_loss(dd))
            w.restore()
            clean=np.array([differences(a,b) for a,b in zip(probe(s,F,i),ref)])
            assert np.max(clean)<1e-4,clean
            put(file,dict(seq=seq,frame=i,groups=8,fresh_tokens=144,features=X.tolist(),label=y.tolist(),
               single=np.array(single).tolist(),none=worst.tolist(),restore=clean.tolist(),policies=records))
            print('event',split,seq,i,'baseline loss',round(loss,3),flush=True)
            del w
    finally:s.close()
@torch.inference_mode()
def study(m):
    for seq in TRAIN:study_one(m,seq,'discovery',None)
    files=sorted((OUT/'discovery').glob('*/*.json'));assert len(files)==12
    est=fit(files)
    put(OUT/'frozen.json',dict(model=est,calibrated_on=[str(f.relative_to(OUT)) for f in files],input='current/prior RGB and prior written spatial page; no future frame or target full pose/depth used in selection or correspondence'))
    for seq in TEST:study_one(m,seq,'unseen',est)
    from quality_roll import run
    run(m,est)
    put(OUT/'complete.json',dict(state='complete'))
