"""Paired teacher/student reads. Only the contribution of earlier committed image patches is adaptable."""
import copy
import gc
import json
from pathlib import Path
import torch
from torch.nn import functional as F

from lingbot_map2 import load_model
from fast_region import install as install_base
from future_values import OUT,ROOT

SHAPES={'teacher':(18,32),'student':(14,24)}
ROLE_WEIGHT={'patch':.5,'special':.5}
HEADS,DIM,LAYERS=16,64,24


def bilinear_indices(outgrid,ingrid,ids):
    """Map output patch centers to the input array, with border replication."""
    h,w=ingrid
    oh,ow=outgrid
    y=((ids//ow+.5)*h/oh-.5).clamp(0,h-1)
    x=((ids%ow+.5)*w/ow-.5).clamp(0,w-1)
    i,j=y.floor().long(),x.floor().long()
    ii,jj=(i+1).clamp(max=h-1),(j+1).clamp(max=w-1)
    iy,ix=y-i,x-j
    return torch.stack((i*w+j,i*w+jj,ii*w+j,ii*w+jj),dim=1),torch.stack(((1-iy)*(1-ix),(1-iy)*ix,iy*(1-ix),iy*ix),dim=1)


def interpolate(x,indices,weights):
    return (x[indices].float()*weights[:,:,None,None]).sum(1)


def attach_capture(owner,role,ids,device):
    shape=SHAPES[role]
    idx,w=bilinear_indices(SHAPES['student'],shape,ids)
    sp=torch.arange(shape[0]*shape[1],shape[0]*shape[1]+5,device=device)
    factory=owner.cache_factory
    live={'capture':False,'values':[],'features':[],'capture_mass':False,'past_mass':[]}
    def make(**kw):
        cache=factory(**kw)
        base=cache.run
        @torch.autocast('cuda',enabled=False)
        def observe(layer,q,y):
            if role=='teacher':
                sampled=interpolate(y,idx,w)
            else:
                sampled=y[ids].float()
            live['values'].append(torch.cat((sampled,y[sp].float())))
            if role=='student':
                query=torch.cat((q[ids],q[sp])).transpose(0,1).contiguous().float()
                pages=[page for _,page in cache.pending['active']]
                assert pages[-1]==cache.pending['page'] and len(pages)>1
                kv=cache.pool[layer]
                # All patch pages precede all chronological special tokens in FlashInfer's plan.
                keys=kv[pages,0].flatten(0,1)
                nsp=(cache.count+1)*cache.special
                s_keys=kv[cache.patch_pages:,0].reshape(-1,cache.heads,cache.dim)[:nsp]
                k=torch.cat((keys,s_keys)).transpose(0,1).float()
                logits=torch.bmm(query,k.transpose(-2,-1))/cache.dim**.5
                attn=logits.softmax(-1)
                num=(len(pages)-1)*cache.patches
                if live['capture_mass']:
                    mass=attn[...,:num].sum(-1)
                    live['past_mass'].append(torch.stack((mass[:,:-5].mean(),mass[:,-5].mean(),mass[:,-4:].mean())))
                past=kv[pages[:-1],1].flatten(0,1).transpose(0,1).float()
                derivative=torch.bmm(attn[...,:num],past).transpose(0,1)
                live['features'].append(derivative)
                if layer==0 and not live.get('checked'):
                    vals=kv[pages,1].flatten(0,1)
                    s_vals=kv[cache.patch_pages:,1].reshape(-1,cache.heads,cache.dim)[:nsp]
                    recon=torch.bmm(attn,torch.cat((vals,s_vals)).transpose(0,1).float()).transpose(0,1)
                    obs=live['values'][-1]
                    rel=((obs-recon).square().mean()/obs.square().mean()).sqrt().item()
                    if rel>.02:
                        raise ValueError(f'FlashInfer attention support or ordering mismatch: {rel}')
                    live['checked']=rel
        def run(layer,q):
            y=base(layer,q)
            if live['capture']:
                observe(layer,q,y)
            return y
        cache.run=run
        return cache
    owner.cache_factory=make
    return live


class Moments:
    def __init__(self,device):
        shape=(LAYERS,HEADS,DIM,DIM)
        self.g=torch.zeros(shape,device=device)
        self.b=torch.zeros_like(self.g)
        self.d=torch.zeros((LAYERS,HEADS),device=device)
        self.n=0

    def add(self,x,target):
        x=x.transpose(1,2).contiguous().float()
        target=target.transpose(1,2).contiguous().float()
        self.g+=x.transpose(-1,-2)@x
        self.b+=x.transpose(-1,-2)@target
        self.d+=target.square().sum((-1,-2))
        self.n+=x.shape[-2]

    def evaluate(self,weight,strength,*,per_layer=False):
        w=weight*strength
        numerator=self.d+(w*(self.g@w)).sum((-1,-2))-2*(self.b*w).sum((-1,-2))
        if per_layer:
            return (numerator.sum(-1)/self.d.sum(-1).clamp_min(1e-12)).tolist()
        return (numerator.sum()/self.d.sum()).item()

    def solve(self):
        scale=self.g.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-9)*.05
        return torch.linalg.solve(self.g+scale[...,None,None]*torch.eye(DIM,device=self.g.device),self.b)


def combine(a,b):
    out=Moments(a.g.device)
    for term in ('g','b','d'):
        setattr(out,term,.5*getattr(a,term)/a.n+.5*getattr(b,term)/b.n)
    out.n=1
    return out


def main():
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    dev=torch.device('cuda')
    m=ROOT/'weight/lingbot-map-v2-base-streaming'
    high=load_model(m/'model_weights.pt',config=m/'config.json',compile=False,depth=False)
    low=copy.copy(high)
    install_base(high,'native');install_base(low,'uniform_384')
    ids=torch.arange(0,14*24,7,device=dev)
    teacher=attach_capture(high,'teacher',ids,dev)
    student=attach_capture(low,'student',ids,dev)
    samples=torch.arange(0,14*24,3,device=dev)
    hi,weight=bilinear_indices(SHAPES['student'],SHAPES['teacher'],samples)
    data=json.loads((ROOT/'outputs/lingbot2_training_free/manifest.json').read_text())
    byscene={}
    for clip in data['calibration']:
        if clip['dataset']=='arkitscenes':
            byscene.setdefault(clip['scene'],clip)
    scenes=sorted(byscene)
    if len(scenes)<9:raise ValueError('Insufficient separate ARKit rooms')
    train=scenes[:8];test=scenes[-3:]
    configuration=dict(train=train,holdout=test,frames=22,commit='prefix8 then every fourth frame',
                       matched_query_rows=int(len(ids)),role_weight=ROLE_WEIGHT,ridge=.05,shrinkages=[.35,1.],
                       layer_target='native attention output evaluated at spatially corresponding patch rays and exact special queries',
                       causal_predictor='exact student attention-weighted value integral over prior committed image patches only')
    (OUT/'protocol.json').write_text(json.dumps(configuration,indent=2))
    train_m={k:Moments(dev) for k in ('patch','special','token')}
    models=None
    result={}
    layers={}
    masses={}
    with torch.inference_mode():
        for scene in train+test:
            if scene==test[0]:
                models={'response':combine(train_m['patch'],train_m['special']).solve(),'token':train_m['token'].solve()}
                tmp=OUT/'corrections.tmp'
                torch.save({k:v.cpu() for k,v in models.items()},tmp);tmp.replace(OUT/'corrections.pt')
            moments=train_m if scene in train else {k:Moments(dev) for k in ('patch','special','camera','register','token')}
            student['capture_mass']=scene in test
            past_mass=[]
            with high.create_stream(output_device='cuda') as h,low.create_stream(output_device='cuda') as l:
                for i,path in enumerate(byscene[scene]['images'][:22]):
                    commit=i<8 or i%4==0
                    for capture in (student,teacher):
                        capture['capture']=i>=8 and not commit
                        capture['values'].clear();capture['features'].clear()
                        capture['past_mass'].clear()
                    frame=high.prepare(path).to(dev)
                    h.online(frame,persistent=commit);l.online(frame,persistent=commit)
                    if i>=7 and commit:
                        pages=list(h._paged.active) if i==7 else [h._paged.active[-1]]
                        lowpages=dict(l._paged.active)
                        for ti,p in pages:
                            lp=lowpages[ti]
                            vh=torch.stack([interpolate(k[p,1],hi,weight) for k in h._paged.pool])
                            vl=torch.stack([k[lp,1,samples] for k in l._paged.pool]).float()
                            moments['token'].add(vl,vh-vl)
                    if teacher['capture']:
                        dy=torch.stack(teacher['values'])-torch.stack(student['values'])
                        x=torch.stack(student['features'])
                        moments['patch'].add(x[:,:-5],dy[:,:-5])
                        moments['special'].add(x[:,-5:],dy[:,-5:])
                        if scene in test:
                            moments['camera'].add(x[:,-5:-4],dy[:,-5:-4])
                            moments['register'].add(x[:,-4:],dy[:,-4:])
                            past_mass.append(torch.stack(student['past_mass']))
            for capture in (student,teacher):capture['values'].clear();capture['features'].clear()
            del h,l
            gc.collect()
            if scene in test:
                result[scene]={key:{f'{name}_{strength:g}':moment.evaluate(w,strength) for name,w in models.items() for strength in (.35,1.)} for key,moment in moments.items()}
                layers[scene]={key:{name:moment.evaluate(w,.35,per_layer=True) for name,w in models.items()} for key,moment in moments.items()}
                masses[scene]=dict(zip(('patch','camera','register'),torch.stack(past_mass).mean(0).transpose(0,1).tolist()))
            print(scene,'train' if scene in train else result[scene],flush=True)
    out={'heldout_ratio_to_uncorrected_mse':result,'layer_ratios_at035':layers,'past_patch_attention_mass_by_layer':masses,'agreement_relative_rmse_first_native_kernel':student['checked'],
         'note':'Held-out teacher-read error under exogenous clean Q/K/V; recursive end-to-end state requires an independent task check.'}
    (OUT/'attention_validation.json').write_text(json.dumps(out,indent=2))
    print(out,flush=True)


if __name__=='__main__':main()
