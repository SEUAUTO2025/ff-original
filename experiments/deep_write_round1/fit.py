"""Whole-sequence held-out calibration of target encoder innovation to genuine late entrance updates."""
import json,gc
import numpy as np
import torch,cv2
from deep import ROOT,OUT,Deep,FIRST
from run import DATA,Regional,Stream,dump
from write import attempt
from lingbot_map2.utils.load_fn import uniform_keyframe_ids
CAL=['kitti/06','kitti/09','7scenes/chess','7scenes/stairs','vbr/diag_train0_processed_aligned','vbr/ciampino_train1_processed_aligned']

@torch.inference_mode()
def collect(model,seq):
    folder=OUT/'calibration';folder.mkdir(exist_ok=True);file=folder/(seq.replace('/','-')+'.npz')
    if file.exists():return
    meta=json.loads((DATA/seq/'manifest.json').read_text());commits=set(uniform_keyframe_ids(meta['frames']));ss=Regional(model,'matching');model._stream=ss;wr=Deep(ss,'collect')
    device=model.device;gg=torch.zeros(1024,1024,device=device);gy=torch.zeros_like(gg);energy=0.;n=0;ord_=0;nsuccess=0;zero_pair=[];rng=np.random.default_rng(1729)
    try:
        for i,path in enumerate(meta['images'][:328]):
            ss.rid=i;fr=model.prepare(path).to(device)
            if i not in commits:
                if i-ss.anchor_id>=4:
                    p=Stream.online(ss,fr,persistent=False);ss.anchor_update(fr,p)
                else:ss.online(fr,persistent=False)
                continue
            wr.frame=fr;cheap=i>=8 and ord_%(2 if i<164 else 4)!=0;cand=attempt(ss,fr) if cheap and wr.donor is not None else None
            p=Stream.online(ss,fr,persistent=True)
            if p is None:continue
            if cand is not None:
                ids=wr.correspond(cand);e,h=wr.state();e0,h0=wr.donor
                pick=torch.as_tensor(rng.choice(576,160,False),device=device);ix=ids[pick];x=e[5+pick].float()-e0[5+ix].float();y=h[5+pick].float()-h0[5+ix].float();
                gg+=x.T@x;gy+=x.T@y;ev=float(y.square().sum());energy+=ev;n+=len(x);nsuccess+=1
                zero_pair.append([i,int(wr.cur['t']),float(x.square().mean()),float(y.square().mean())]);ss.anchor_update(fr,cand)
            else:wr.remember(p);ss.anchor_update(fr,p)
            if i>=8:ord_+=1
    finally:wr.close();ss.close()
    assert nsuccess>=1,(seq,nsuccess)
    temp=file.with_suffix('.partial.npz');np.savez(temp,xx=gg.cpu().numpy(),xy=gy.cpu().numpy(),yy=np.array(energy),n=np.array(n),events=np.array(zero_pair));temp.replace(file);print('DEEP_CAL',seq,nsuccess,n,flush=True)

def fit():
    final=OUT/'weights.npz'
    if final.exists():return
    stats=[]
    for seq in CAL:
        with np.load(OUT/'calibration'/(seq.replace('/','-')+'.npz')) as z:
            en=float(z['yy']);stats.append(dict(G=torch.tensor(z['xx']/en,device='cuda'),C=torch.tensor(z['xy']/en,device='cuda'),n=int(z['n'])))
    def solve(train,reg):
        G=sum(a['G'] for a in train)/len(train);C=sum(a['C'] for a in train)/len(train);eye=torch.eye(1024,device=G.device,dtype=G.dtype);lam=reg*G.trace()/1024
        W=torch.linalg.solve(G+lam*eye,C);diag=C.diag()/(G.diag()+lam);return W,diag
    def loss(m,w):
        if w.ndim==1:return float(1+(w.square()*m['G'].diag()).sum()-2*(w*m['C'].diag()).sum())
        return float(1+((m['G']@w)*w).sum()-2*(w*m['C']).sum())
    scores={};weights={};frozen={}
    for name in ('diag','ridge'):
        grid=[];idx=0 if name=='ridge' else 1
        for reg in (.025,.15,.75,3.):
            curr=[[] for _ in range(3)]
            for h in range(len(stats)):
                W=solve([m for i,m in enumerate(stats) if i!=h],reg)[idx]
                for j,a in enumerate((.5,1.,1.5)):curr[j].append(loss(stats[h],W*a))
            for a,m in zip((.5,1.,1.5),curr):grid.append(dict(reg=reg,gain=a,mean=np.mean(m).item(),loss=m))
        chosen=min(grid,key=lambda p:p['mean']);W=solve(stats,chosen['reg'])[idx]*chosen['gain'];weights[name]=W.cpu().numpy();frozen[name]=chosen
    frozen.update(train=CAL,patch_rows=[s['n'] for s in stats],note='Relative teacher entrance MSE, per-video equal normalized by donor-copy error; no GT. Hyperparameters held out by whole video.')
    dump(OUT/'frozen.json',frozen);temp=final.with_suffix('.partial.npz');np.savez(temp,**weights);temp.replace(final);print('DEEP_FROZEN',frozen['diag'],frozen['ridge'],flush=True)
