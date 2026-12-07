"""Collect canonical teacher memory; fit regularized maps on six disjoint calibration sequences."""
import json
import numpy as np
import torch
from collections import deque
from pathlib import Path
from learned import OUT,ROOT,D_SP,state_snapshot,features,thumbnail,pose_info,gain,CameraInput
from write import Writer,attempt
from run import DATA,Regional,Stream
from lingbot_map2.utils.load_fn import uniform_keyframe_ids

CAL=['kitti/06','kitti/09','7scenes/chess','7scenes/stairs','vbr/ciampino_train1_processed_aligned','vbr/diag_train0_processed_aligned']

@torch.inference_mode()
def collect(model,seq):
    folder=OUT/'calibration';folder.mkdir(parents=True,exist_ok=True)
    fn=folder/(seq.replace('/','-')+'.npz')
    if fn.exists():return
    meta=json.loads((DATA/seq/'manifest.json').read_text());commit=uniform_keyframe_ids(meta['frames'],prefix=8)
    s=Regional(model,'matching');model._stream=s;w=Writer(s,'project');head=CameraInput(model)
    states=[];sampled=[];table=[];rolling=deque(maxlen=5);poseref=[]
    try:
        for ord_,i in enumerate(commit[:105]):
            fr=model.prepare(meta['images'][i]).to(model.device);s.rid=i
            capture=(8<=ord_<34) or (80<=ord_<105)
            if capture and states and rolling:
                thumb=thumbnail(fr);ref=s.anchor
                for lag in (1,2,3):
                    if len(rolling)<lag:continue
                    donor=rolling[-lag]
                    if ord_-donor['t']!=lag:continue
                    s.anchor=donor['anchor']
                    p=attempt(s,fr)
                    if p is None:continue
                    P=p['poses_c2w'][-1].reshape(4,4).float().cpu().numpy()
                    f=features(donor,P,thumb,ord_)
                    # Most recent native predecessor separated by 2/4 writes, as in live alternating schedules.
                    prev=next((x for x in reversed(rolling) if x['t']==donor['t']-(2 if lag==1 else 4)),None)
                    table.append((len(states),donor['idx'],prev['idx'] if prev else -1,gain(prev,donor,P)))
                    sampled.append(f)
                s.anchor=ref
            p=Stream.online(s,fr,persistent=True)
            if p is None:continue
            if not capture:
                rolling.clear()
                continue
            s.anchor_update(fr,p);w.remember(p)
            snapshot=state_snapshot(w)
            if not states:
                ap,ao=w.sp_addresses(s._count-1)
                chk=s._paged.pool[0][ap,0,ao].float().view(5,16,32,2)
                raw=torch.view_as_real(torch.view_as_complex(chk)*w.phase(s._count-1)[:5,None].conj()).flatten(-2)
                np.testing.assert_allclose(snapshot[:5120].cpu().numpy(),raw.flatten().cpu().numpy(),rtol=1.e-5,atol=2.e-5)
            P,scale,thumb=pose_info(p,fr)
            states.append(torch.cat((snapshot,head.latest.float())).half().cpu().numpy())
            rolling.append(dict(t=ord_,idx=len(states)-1,anchor=s.anchor,pose=P,scale=scale,thumb=thumb))
            poseref.append(ord_)
    finally:
        head.close();s.close()
    if not table:raise RuntimeError(f'No accepted calibration matches in {seq}')
    tmp=fn.with_suffix('.partial.npz')
    np.savez(tmp,states=np.stack(states),x=np.stack(sampled),pairs=np.array(table),state_ordinal=poseref)
    tmp.replace(fn)
    print('CALIBRATED',seq,len(table),len(states),flush=True)

def fit():
    dest=OUT/'fit.npz'
    if dest.exists():return
    entries=[];offset=0;allx=[];pairs=[];groups=[];state_list=[]
    for n,seq in enumerate(CAL):
        f=OUT/'calibration'/(seq.replace('/','-')+'.npz')
        with np.load(f) as z:
            sta=z['states'];ix=z['pairs'];allx.append(z['x'])
        ix[:,:2]+=offset;ix[:,2]=np.where(ix[:,2]>=0,ix[:,2]+offset,-1)
        groups.extend([n]*len(ix));state_list.append(sta);pairs.append(ix);offset+=len(sta)
    states=np.concatenate(state_list);del state_list
    x=np.concatenate(allx);pa=np.concatenate(pairs);g=np.array(groups)
    t,d,p=pa[:,:3].astype(int).T;prev=np.where(p>=0,p,d);proj=pa[:,3,None].astype(np.float32)
    width=states.shape[-1]
    rng=np.random.default_rng(319247)
    # Equal sample of spatial-special group and iterative camera-head tail.
    pick=np.r_[rng.choice(D_SP,2048,False),rng.choice(np.arange(D_SP,width-2048),2048,False)]
    small=states[:,pick].astype(np.float32)
    Y=small[t]-small[d];V=(small[d]-small[prev])*proj
    def featureset(which):return x[:,:16] if which=='pose' else x
    def solve(xtr,reg):
        weights=np.ones(len(xtr),np.float32)
        return np.linalg.solve(xtr.T@(weights[:,None]*xtr)/len(weights)+np.eye(xtr.shape[1],dtype=np.float32)*reg,xtr.T*weights[None,:]/len(weights))
    def score(res,ref):
        v=[float(np.mean(r*r)/max(np.mean(y*y),1e-9)) for r,y in zip(np.hsplit(res,2),np.hsplit(ref,2))]
        return .5*sum(v)
    pars={}; records={}
    for typ in ('pose','appearance'):
        F=featureset(typ);grid=[]
        for reg in (.02,.15,1.):
            for av in (0.,.5):
                losses=[]
                for hold in range(len(CAL)):
                    tr=g!=hold;te=~tr;sd=np.sqrt(np.mean(F[tr]**2,axis=0)).clip(1e-4,None);A=np.clip(F/sd,-5,5).astype(np.float32)
                    xt=solve(A[tr],reg);rr=A[te]@(xt@(Y[tr]-av*V[tr]))+av*V[te]-Y[te]
                    losses.append(score(rr,Y[te]))
                grid.append((np.mean(losses),reg,av,losses))
        _,reg,av,loss=min(grid,key=lambda q:q[0]);sd=np.sqrt(np.mean(F**2,axis=0)).clip(1e-4,None);B=solve(np.clip(F/sd,-5,5).astype(np.float32),reg)
        W=np.empty((B.shape[0],width),np.float32)
        for lo in range(0,width,2048):
            sl=slice(lo,min(lo+2048,width));a=states[:,sl].astype(np.float32)
            delta=a[t]-a[d];v=(a[d]-a[prev])*proj
            W[:,sl]=B@(delta-av*v)
        pars[typ+'_W']=W;pars[typ+'_scale']=sd;pars[typ+'_velocity']=av
        records[typ]={'reg':reg,'velocity':av,'calibration_LoSO_relative_mse':loss,'mean':np.mean(loss),'trial_grid':grid}
    records['velocity']=[score((V-Y)[g==h],Y[g==h]) for h in range(len(CAL))]
    records['sequences']=CAL;records['n_samples']={seq:int((g==i).sum()) for i,seq in enumerate(CAL)}
    records['chosen']=min(('pose','appearance'),key=lambda k:records[k]['mean'])
    records['measurement']='Two equal state groups (camera head bank, special patch tokens), unbiased fixed dimensional subsample, teacher current state as target. No holdout sequence used in fit; gauge rotation removed from special keys.'
    (OUT/'frozen.json').write_text(json.dumps(records,indent=2))
    temp=dest.with_suffix('.partial.npz');np.savez(temp,**pars);temp.replace(dest)
    print('FROZEN WRITER',[(k,records[k]['mean']) for k in ('pose','appearance')],np.mean(records['velocity']),flush=True)
