"""Solve low-rank patch-state corrections from real future attention reads.

Teacher and cheap page differ in both keys and values. Keeping all other pages
fixed, the change in the conditional mean needed on the cheap page is exactly
(1 - Z_true/Z_proxy) * O_full + (Z_true/Z_proxy) * mean_true - mean_proxy.
The student approximates it as attention_proxy @ X @ W. Future queries and
the native full output are used only for calibration.
"""
from pathlib import Path
import sys,json,math
import numpy as np,torch,cv2
from writer import Predictor,ROOT,OUT
for name in ('experiments/surface_budget','experiments/motion_writer_round1'):
    sys.path.insert(0,str(ROOT/name))
from ling_exp import Regional
from write import attempt
from lingbot_map2.aggregator.stream import Stream
from lingbot_map2.utils.load_fn import uniform_keyframe_ids
DATA=ROOT/'evaluation/lingbot2_vs_abot_20261130/data'
SETS=['kitti/09','7scenes/chess','vbr/diag_train0_processed_aligned','kitti/06','7scenes/stairs','vbr/ciampino_train1_processed_aligned']

class Moments:
    def __init__(self,F,dev):
        self.ta=torch.zeros(F,F,device=dev)
        self.tb=torch.zeros(24,16,F,64,device=dev)
        self.ra=torch.zeros(24,16,F,F,device=dev);self.rb=torch.zeros_like(self.tb)
        self.te=torch.zeros(24,16,device=dev);self.re=torch.zeros_like(self.te)
        self.ma=torch.zeros_like(self.ra);self.mb=torch.zeros_like(self.rb);self.me=torch.zeros_like(self.re)
        self.n=self.nr=0
    def add(self,other):
        for key,n in [('ta',other.n),('tb',other.n),('ra',other.nr),('rb',other.nr),('ma',other.nr),('mb',other.nr)]:
            getattr(self,key).add_(getattr(other,key),alpha=1./n)
def ridge(gram,cross,prior,reg):
    scale=gram.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(.0001)
    eye=torch.eye(gram.shape[-1],device=gram.device)
    d=reg*scale[...,None,None]*eye
    return torch.linalg.solve(gram+d,cross+d@prior)
def teacher(model,seq):
    mf=json.loads((DATA/seq/'manifest.json').read_text())
    ids=uniform_keyframe_ids(mf['frames'],prefix=8)
    # Matched visual sources need an established cache, spread events across time.
    writes=[i for i in ids if i>=16 and i+8<min(mf['frames'],860)]
    ids_eval=set(writes[i] for i in np.linspace(0,len(writes)-1,18,dtype=int))
    s=Regional(model,'matching');model._stream=s
    learner=Predictor(s)
    ms=None;n=0;unstable=0;qnum=0
    def get(i):return model.prepare(mf['images'][i]).to(model.device)
    try:
        for i in range(max(ids_eval)+1):
            c=i in ids
            if not c and (s.anchor is None or i-s.anchor_id<4):continue
            fr=get(i);s.rid=i;learner.frame=fr
            eligible=i in ids_eval and learner.cur is not None
            matched=attempt(s,fr) if eligible else None
            if matched is not None:
                X,idx=learner.design(matched)
                old=learner.cur;src=old['page'];srcidx=old['t']
            p=Stream.online(s,fr,persistent=c)
            if p is None:continue
            s.anchor_update(model.prepare(fr),p)
            if matched is not None:
                pool=s._paged;new=pool.count-1;page=dict(pool.active)[new]
                r=(learner.phase(new)[5:]*learner.phase(srcidx)[5:][idx].conj())[:,None]
                if ms is None:ms=Moments(X.shape[1],model.device)
                ms.n+=576;ms.ta+=X.T@X
                base=pool.run
                for l in range(24):
                    pg=pool.pool[l]
                    truth=pg[page,1].float();prev=pg[src,1,idx].float()
                    ms.te[l]+=(truth-prev).square().sum((0,2))
                    ms.tb[l]+=(X.T@(truth-prev).reshape(576,1024)).reshape(X.shape[1],16,64).transpose(0,1)
                for h in (1,4):
                    @torch.autocast("cuda",enabled=False)
                    def observe(layer,q):
                        nonlocal unstable,qnum
                        P=pool.pool[layer]
                        assert not pool.offload_kv
                        O,L=pool.wrapper.run(q.contiguous(),P,return_lse=True)
                        # Packed order is patches then five special queries.
                        qi=torch.cat([torch.arange((i+h)%18,576,32,device=q.device),torch.arange(576,581,device=q.device)])
                        Q=q[qi].transpose(0,1).float();o=O[qi].transpose(0,1).float()
                        Kt=P[page,0].transpose(0,1).float();Vt=P[page,1].transpose(0,1).float()
                        Kp=torch.view_as_real(torch.view_as_complex(P[src,0,idx].float().reshape(576,16,32,2))*r).flatten(-2).transpose(0,1)
                        Vp=P[src,1,idx].transpose(0,1).float()
                        t=Q@Kt.transpose(-1,-2)/8;p0=Q@Kp.transpose(-1,-2)/8
                        log_true=t.logsumexp(-1,keepdim=True);log_proxy=p0.logsumexp(-1,keepdim=True)
                        total_lse=L[qi].T[...,None].float()*math.log(2.)
                        if not n and layer==0 and h==1:
                            pages=[pg for _,pg in pool.pending['active']]
                            patches=P[pages,0,:,0].reshape(-1,64)
                            special=P[pool.patch_pages:,0,:,0].reshape(-1,64)[:(pool.count+1)*5]
                            manual=(torch.cat([patches,special]).float()@Q[0,0]/8).logsumexp(0)
                            assert abs(float(manual-total_lse[0,0,0]))<.08,(manual,total_lse[0,0,0])
                        ratio=(log_true-log_proxy).exp()
                        true_mass=(log_true-total_lse).exp().clamp(max=1)
                        proxy_mass=true_mass/(ratio*(1-true_mass)+true_mass).clamp_min(1.e-10)
                        qnum+=ratio.numel();unstable+=int(((ratio<.25)|(ratio>4)).sum())
                        ratio=ratio.clamp(.25,4.)
                        att=p0.softmax(-1);A=att@X
                        Y=(1-ratio)*o+ratio*(t.softmax(-1)@Vt)-att@Vp
                        ms.ra[layer]+=A.transpose(-1,-2)@A
                        ms.re[layer]+=Y.square().sum((1,2))
                        ms.rb[layer]+=A.transpose(-1,-2)@Y
                        a=A*proxy_mass;y=Y*proxy_mass
                        ms.ma[layer]+=a.transpose(-1,-2)@a;ms.mb[layer]+=a.transpose(-1,-2)@y
                        ms.me[layer]+=y.square().sum((1,2))
                        return O
                    pool.run=observe
                    try:Stream.online(s,get(i+h),persistent=False)
                    finally:pool.run=base
                    ms.nr+=len(range((i+h)%18,576,32))+5
                n+=1
            if c:learner.remember(p)
        assert ms and n>=5,(seq,n)
        print('CAL',seq,n,'events; clipped mass ratio fraction',round(unstable/max(qnum,1),4),flush=True)
        return ms,dict(seq=seq,events=n,clip_frac=unstable/max(qnum,1))
    finally:s.close()
@torch.inference_mode()
def fit(model):
    if (OUT/'weights.pt').exists():return
    total=None;reports=[]
    for j,seq in enumerate(SETS):
        f=OUT/f'moments-{j}.pt'
        if f.exists():
            saved=torch.load(f,map_location=model.device,weights_only=True);r=saved['record']
            ms=Moments(saved['ta'].shape[-1],model.device)
            for k in ('ta','tb','ra','rb','te','re','ma','mb','me','n','nr'):setattr(ms,k,saved[k])
        else:
            ms,r=teacher(model,seq);torch.save({k:getattr(ms,k) for k in ('ta','tb','ra','rb','te','re','ma','mb','me','n','nr')}|dict(record=r),f.with_suffix('.tmp'));f.with_suffix('.tmp').replace(f)
        if total is None:total=Moments(ms.ta.shape[-1],model.device)
        total.add(ms);reports.append(r)
        del ms
    t=total
    token=ridge(t.ta,t.tb,torch.zeros_like(t.tb),.1)
    direct=ridge(t.ra,t.rb,torch.zeros_like(t.rb),.12)
    mass=ridge(t.ma,t.mb,token,.12)
    # Token-fit is a prior; shrink response adjustment using the real per-token covariance.
    lam=.15
    combined=ridge(t.ra+lam*t.ta,t.rb+lam*t.tb,token,.06)
    def coefficient(v):return v.permute(2,0,1,3).reshape(v.shape[2],-1).cpu().bfloat16()
    torch.save({k:coefficient(v) for k,v in [('token',token),('response',direct),('mixed',combined),('mass',mass)]},OUT/'weights.tmp')
    (OUT/'weights.tmp').replace(OUT/'weights.pt')
    (OUT/'fit.json').write_text(json.dumps(reports,indent=2))


@torch.inference_mode()
def audit(model):
    # A future frame probes the frozen same memory plus itself. No intervening
    # writes are simulated, so these are read interventions, not trajectory scores.
    where=OUT/'response_audit.json'
    if where.exists():return
    weights=torch.load(OUT/'weights.pt',weights_only=True,map_location=model.device)
    result=[]
    for seq in ('kitti/04','7scenes/pumpkin'):
        ms,info=teacher(model,seq)
        def ratio(w,gram,cross,energy):
            return float(((energy-2*(cross*w).sum((-2,-1))+(w*(gram@w)).sum((-2,-1))).sum()/energy.sum()).item())
        scores={}
        for name,v in weights.items():
            w=v.float().reshape(-1,24,16,64).permute(1,2,0,3)
            scores[name]=dict(read_response_mse=ratio(w,ms.ra,ms.rb,ms.re),token_mse=ratio(w,ms.ta,ms.tb,ms.te),weighted_read_mse=ratio(w,ms.ma,ms.mb,ms.me))
        result.append(dict(**info,relative_to_transport=scores))
        del ms
    where.write_text(json.dumps(result,indent=2))
