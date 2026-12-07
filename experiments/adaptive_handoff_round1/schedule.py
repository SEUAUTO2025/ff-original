"""Learn the local value of spending one reserved full forward now instead of one step later.

The on-line part has access only to the paid anchor pose, current anchor-relative track,
previously paid geometric discrepancies and the same predetermined memory-write clock.
No evaluation clip length enters the timetable.
"""
import argparse, csv, hashlib, json, math, sys, zlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/write_value_round1/adaptive_handoff'
sys.path.insert(0,str(ROOT/'experiments/pose_handoff_round1'))
from replay import mix, summarize_pose, teacher_scale
from metrics import rotation_rpe_deg, translation_rpe_m

CURRENT=['age','coverage_loss','rotation','translation','angular_rate','translation_rate',
         'orientation_change','relative_speed','forward_fraction']
PREVIOUS=['previous_correction_rate','previous_turn_correction','previous_coverage_loss']
FEATURES=CURRENT+PREVIOUS
RANDOM_SEEDS=48

def angle(mat):
    return np.rad2deg(Rotation.from_matrix(mat).magnitude())

class Clip:
    def __init__(self,path):
        self.path=path
        with np.load(path) as data:
            self.native=data['native_pose'].astype(float)
            self.gt=data['gt_pose'].astype(float)
            self.ok=data['ok']
            self.dep=data['depth_rel']
            self.cov=data['coverage']
            self.com=data['commit']
            self.ids=data['ids']
            self.stride=math.ceil(int(data['source_frames'])/320)
            self.scene=str(data['dataset'])+'/'+str(data['scene'])
            raw=data['match_pose'].astype(float)
        self.n=len(self.native)
        self.rel=np.zeros_like(raw)
        self.feat=np.zeros((*self.ok.shape,len(CURRENT)))
        for t,age in np.argwhere(self.ok):
            if age==0 or t<age:continue
            anchor=t-age
            m=np.linalg.solve(self.native[anchor],raw[t,age])
            self.rel[t,age]=m
            tr=np.linalg.norm(m[:3,3])
            rot=angle(m[:3,:3])
            direction=0.; speed=0.
            if age>1 and self.ok[t-1,age-1]:
                old=self.rel[t-1,age-1]
                last_step=m[:3,3]-old[:3,3]
                norm1=np.linalg.norm(old[:3,3]);norm2=np.linalg.norm(last_step)
                direction=1-np.clip(last_step@old[:3,3]/max(norm1*norm2,1.e-8),-1,1)
                speed=np.clip(np.log((norm2+1.e-5)/(norm1/(age-1)+1.e-5)),-3,3)
            self.feat[t,age]=[age/6,1-self.cov[t,age],np.log1p(rot),np.log1p(tr),
                np.log1p(rot/age),np.log1p(tr/age),direction,speed,abs(m[2,3])/max(tr,1.e-6)]
        self.scale=teacher_scale(self.native,self.gt)
        self.cache={}
        self.step_gt=np.linalg.solve(self.gt[:-1],self.gt[1:])
        idx=np.arange(self.n-1)
        g=self.gt
        native=self.native
        self.tr_norm=max(1.e-4,np.median(translation_rpe_m(native[idx],native[idx+1],g[idx],g[idx+1],self.scale)))
        self.rot_norm=max(.01,np.median(rotation_rpe_deg(native[idx],native[idx+1],g[idx],g[idx+1])))
    def prior_stats(self,t,age):
        anchor=t-age
        m=self.rel[t,age]
        delta=np.linalg.solve(self.native[anchor]@m,self.native[t])
        return np.array([np.log1p(np.linalg.norm(delta[:3,3])/(1.e-4+np.linalg.norm(m[:3,3]))),
                         np.log1p(angle(delta[:3,:3])/age),1-self.cov[t,age]])
    def train_cost(self,t,anchor,delay):
        # Both alternatives start with the same native anchor and past emitted pose.
        # Ground-truth only supplies labels here. A failed proposal always pays the full forward.
        p=self.native[anchor]
        prev=p@self.rel[t-1,t-1-anchor] if t-1>anchor else p
        cumulative=0.
        for off in range(5):
            i=t+off; age=i-anchor;ok=self.ok[i,age]
            full=(off==delay or self.com[i] or not ok)
            if ok:
                current=p@self.rel[i,age]
                if full:current=mix(current,self.native[i],.5)
            else:current=self.native[i]
            d=np.linalg.solve(prev,current)
            target=self.step_gt[i-1]
            tr=np.linalg.norm(d[:3,3]*self.scale-target[:3,3])/self.tr_norm
            rot=angle(target[:3,:3].T@d[:3,:3])/self.rot_norm
            dep=0 if full else self.dep[i,age]*100
            cumulative+=.4*np.log1p(tr)+.4*np.log1p(rot)+.2*np.log1p(dep)
            prev=current
            if full:anchor=i;p=current
        return cumulative
    def timetable(self,H):
        # Sole known future information is the source-length-derived Uniform320 timetable.
        # Use fixed raw-index phase, including beyond the artificial end of a table.
        # In original native inference commits start at raw index 8, stride=ceil(N/320).
        first=int(self.ids[0])
        assert np.array_equal(self.com[1:],((self.ids[1:]-8)%self.stride)==0)
        prev=0
        blocks=[]
        while prev<self.n:
            raw=first+prev
            dist=self.stride-(raw-8)%self.stride
            assert dist>0
            n=(dist-1)//H
            for k in range(1,n+1):
                center=prev+int(np.floor(k*dist/(n+1)+.5))
                # Nonoverlapping discrete booking slots; favour an actual separation of >=2.
                left=max(prev+1,center-2,prev+int(np.floor((k-.5)*dist/(n+1)))+1)
                right=min(prev+dist-1,center+2,prev+int(np.floor((k+.5)*dist/(n+1))))
                blocks.append((left,center,right))
            prev+=dist
        return blocks

def fit(frames,mask='current'):
    X=[];Y=[];group=[]
    for c in frames:
        for t in range(3,c.n-4):
            if c.com[t] or c.com[t+1]:continue
            for age in range(2,min(t,8)+1):
                if not(c.ok[t,age] and c.ok[t-1,age-1]):continue
                a=t-age
                # A known prior commit would have replaced the hypothetical anchor.
                if c.com[a+1:t].any():continue
                k=(t,age)
                if k not in c.cache:c.cache[k]=c.train_cost(t,a,1)-c.train_cost(t,a,0)
                if mask=='previous':
                    # The first committed native boundary after an artificial window has no donor.
                    oldage=min(a,4)
                    s=c.prior_stats(a,oldage) if oldage and c.ok[a,oldage] and not c.com[a-oldage+1:a].any() else np.zeros(3)
                    feat=s
                elif mask=='lag':feat=c.feat[t-1,age-1]
                else:feat=c.feat[t,age]
                X.append(feat);Y.append(c.cache[k]);group.append(c.scene)
    X=np.array(X);y=np.array(Y);group=np.array(group)
    # Equal weight per represented calibration scene, including when a scene supplies few slots.
    wt=np.array([1/(group==s).sum() for s in group]);wt/=wt.sum()
    mu=wt@X;sd=np.maximum(np.sqrt(wt@((X-mu)**2)),.025)
    zz=np.clip((X-mu)/sd,-5,5);Z=np.c_[np.ones(len(X)),zz]
    R=.25*np.eye(Z.shape[1]);R[0,0]=0
    w=np.linalg.solve((Z.T*wt)@Z+R,(Z.T*wt)@y)
    scores=Z@w
    # Use weighted development quartiles as stopping thresholds for 1st, 2nd, ... visits.
    order=np.argsort(scores);cdf=np.cumsum(wt[order])-wt[order]/2
    q=np.interp([.8,.65,.50,.35,.2],cdf,scores[order])
    return dict(mu=mu.tolist(),sd=sd.tolist(),coef=w.tolist(),q=q.tolist(),n=len(y),counts={s:int((group==s).sum()) for s in sorted(set(group))})

def rule(model,x):
    return model['coef'][0]+np.array(model['coef'][1:])@np.clip((x-model['mu'])/model['sd'],-5,5)

def sim(c,H,mode,models,seed=0,metrics=True):
    flex=mode not in ['age','stock'];blocks=c.timetable(H) if flex else [];ix=0;done=False
    rng=np.random.default_rng(20261205+(zlib.crc32(c.path.stem.encode())&0xffffffff)+seed*65537)
    if mode=='random':choices=[rng.integers(low,high+1) for low,_,high in blocks]
    prevstat=np.zeros(3);a=0;out=[c.native[0]];depth=[];nfull=1;fallback=0;optional=0;early=0;late=0;avg=0.;nbridges=0; mask=[0]
    for t in range(1,c.n):
        age=t-a;assert age<c.ok.shape[1],(c.scene,age)
        ok=c.ok[t,age];full=c.com[t] or not ok
        while ix<len(blocks) and blocks[ix][2]<t:ix+=1;done=False
        valid=(ix<len(blocks) and blocks[ix][0]<=t<=blocks[ix][2] and not done)
        if not flex:wanted=age>=H
        elif valid:
            left,center,right=blocks[ix]
            if mode=='clock':wanted=t>=center
            elif mode=='random':wanted=t>=choices[ix]
            elif mode=='early':wanted=True
            elif mode=='late':wanted=t==right
            elif mode in ('current','lag','previous'):
                if t==right or not ok:wanted=True
                else:
                    x=c.feat[t,age] if mode=='current' else (c.feat[t-1,age-1] if mode=='lag' and age>1 and c.ok[t-1,age-1] else (np.zeros(len(CURRENT)) if mode=='lag' else prevstat))
                    model=models[mode];pct=(t-left+1)/(right-left+1)
                    i=min(4,max(0,int(np.floor(5*pct))-1))
                    wanted=rule(model,x)>=model['q'][i]
            else:raise ValueError(mode)
        else:wanted=False
        isfull=bool(full or wanted)
        if ok:
            pred=out[a]@c.rel[t,age]
            if isfull:
                pred=c.native[t] if mode=='stock' else mix(pred,c.native[t],.5)
                nbridges+=1
                prevstat=c.prior_stats(t,age)
        else:pred=c.native[t];prevstat=np.zeros(3)
        if isfull:
            nfull+=1;fallback+=int(not ok and not c.com[t] and not wanted)
            optional+=int(not c.com[t])
            if valid:
                done=True;early+=int(t<center);late+=int(t>center);avg+=t-center
            a=t
        mask.append(int(isfull));depth.append(0 if isfull else 100*c.dep[t,age])
        out.append(pred)
    base=dict(clip=c.path.stem,scene=c.scene,mode=mode,H=H,seed=seed,nfull=nfull,fallback=fallback,optional=optional,bridges=nbridges,early=early,late=late,offset_sum=avg,frames=c.n,depth=float(sum(depth)/c.n),mask=''.join(map(str,mask)))
    if metrics:
        d=summarize_pose(np.array(out),c.gt,c.scale,native_poses=c.native)
        base.update({k:d[k] for k in ('ate_common_m','ate_local_sim3_m','rpe_rotation_deg','rpe_translation_m')})
    return base

def run():
    sel=argparse.ArgumentParser();sel.add_argument('phase',choices=['lock','holdout']);args=sel.parse_args()
    inputs=ROOT/'outputs';lock=OUT/'locked.json'
    script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if args.phase=='lock':
        files=sorted((inputs/'key4_effect_v2/train_pairs').glob('*.npz'));clips=[Clip(p) for p in files]
        assert len(clips)==6
        models={k:fit(clips,k) for k in ('current','lag','previous')}
        record=dict(source_sha256=script,train=[p.stem for p in files],model=models,
            primary='current at H6 and H8 vs deterministic evenly-spaced clock at same mandatory and booking slots; also compare paid full counts and exact-realized-budget random schedules.',
            costs='Every frame attempts matching and, if full and supported, bridges with fixed scalar 0.5. One booking per metadata-only slot; failures may force extra neural calls. Include Age4/6/8 and lag/previous/early/late/random controls.',
            criterion='On equally weighted distinct held scenes need >=3% lower both RPE vs flexible clocks, common ATE and depth <=1.02x, actual full <=1.01x, also beat same-budget random schedules and lag. At least 3 changed held scenes across 2 datasets before proposing live trial.',
            no_future='Inputs available by decision time: current anchor-relative PnP and coverage, last paid disagreement; right end of current booking known from Uniform320 only. Labels may use later observations in training scenes. Source window length not used by timetable.')
        if lock.exists():assert json.loads(lock.read_text())==record
        else:lock.write_text(json.dumps(record,indent=2))
        phase='development'
    else:
        record=json.loads(lock.read_text());assert script==record['source_sha256']
        models=record['model'];files=sorted((inputs/'key4_refresh_value/pairs').glob('*.npz'))+sorted((inputs/'key4_effect_v2/test_pairs').glob('*.npz'))
        clips=[Clip(p) for p in files];assert len(clips)==15 and len({c.scene for c in clips})==9
        phase='holdout'
    rows=[]
    for c in clips:
        for H in (4,6,8):
            if H==4:rows.extend(sim(c,H,k,models) for k in ['age','stock']);continue
            rows.extend(sim(c,H,k,models) for k in ['age','clock','current','previous','lag','early','late'])
            rows.extend(sim(c,H,'random',models,seed=i) for i in range(RANDOM_SEEDS))
    with (OUT/(phase+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    print(phase,len(rows),flush=True)

if __name__=='__main__':run()
