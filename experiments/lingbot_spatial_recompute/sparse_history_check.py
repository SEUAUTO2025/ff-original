"""CPU direct attention checks for ring eviction, exact anchors and long-memory special tails."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from sparse_history import DEN,SampledPages,SparseReader,describe


def attention(q,k,v,bias=0):
    logit=torch.einsum('nhd,shd->nhs',q,k)/math.sqrt(q.shape[-1])+bias
    return torch.einsum('nhs,shd->nhd',logit.softmax(-1),v),logit.logsumexp(-1)/math.log(2)


class DenseReader:
    def plan(self,q_ind,kv_ind,pages,last,heads,kv_heads,dim,page_size,**kw):
        self.pages=pages;self.n=page_size*(len(pages)-1)+int(last[0])
    def run(self,q,store,return_lse):
        page=store[self.pages].transpose(0,1)
        k,v=page.flatten(1,2)[:,:self.n]
        return attention(q,k,v)


def merge(a,la,b,lb):
    base=torch.logaddexp2(la,lb)
    return a*(la-base).exp2()[...,None]+b*(lb-base).exp2()[...,None],base


def exercise(mode,constant_cell):
    torch.manual_seed(340)
    s,win,n=8,3,120
    h,d=1,4
    pages=s+win+1;patches=576
    cpu=SimpleNamespace(scale=s,window=win,patch_pages=pages,patches=patches,special=5,offload_kv=False,
        dtype=torch.float32,heads=h,dim=d,device=torch.device('cpu'),count=0,
        pool=[torch.empty(pages+math.ceil((n+1)*5/patches),2,patches,h,d)])
    cpu.sampled_history=small=SampledPages(cpu,[0],mode)
    att=SparseReader.__new__(SparseReader)
    att.full=DenseReader();att.thin=DenseReader();att.merge=merge;att.count=-1;att.q=14
    free=list(range(pages-1,-1,-1));valid=[];special=[];exact={};phases=[];checked=[]
    query=torch.randn(2,h,7,d)
    for i in range(n+1):
        slot=free[-1]
        active=valid+[(i,slot)]
        active=[(t,p) for t,p in active if t<s or t>=max(s,i+1-win)]
        cpu.count=i;cpu.pending=dict(page=slot,active=active)
        if i in (8,9,12,16,117,120):
            pre,post,sp,ids=describe(cpu)
            assert sp==5*i and len(pre)==8 and len(post)==min(i-s,win-1)
            assert (i<116 or len(ids)>s+1)
            att.plan(cpu);out,lse=att.run(cpu,0,query)
            full=[exact[t] for t,p in active[:-1] if t<s]+special
            dense=torch.cat(full,dim=1)
            small_rows=[exact[t][:,small.indices[small.logical_ids[p][1]]] for t,p in post]
            packed=torch.cat([dense]+small_rows,dim=1)
            q=query.transpose(1,2).reshape(-1,h,d)
            bias=torch.zeros(packed.shape[1]);bias[dense.shape[1]:]=math.log(DEN)
            exp,log=attention(q,packed[0],packed[1],bias)
            assert torch.allclose(out,exp,atol=5e-6) and torch.allclose(lse,log,atol=3e-5)
            if constant_cell:
                spread=torch.cat([dense]+[exact[t] for t,p in post],dim=1)
                ex,ls=attention(q,spread[0],spread[1])
                assert torch.allclose(out,ex,atol=5e-6) and torch.allclose(lse,ls,atol=3e-5)
            checked.append(i)
        if i==n:break
        kv=torch.randn(2,patches,h,d)
        if constant_cell:kv[:,small.cells]=kv[:,small.cells[:,:1]].clone().expand(-1,-1,DEN,-1,-1)
        spec=torch.randn(2,5,h,d)
        cpu.pool[0][slot].copy_(kv);exact[i]=kv;special.append(spec)
        start=i*5
        for j in range(5):
            pg,off=divmod(start+j,patches)
            cpu.pool[0][pages+pg,:,off]=spec[:,j]
        small.append(cpu)
        if i>=s:phases.append(small.logical_ids[slot-s][1])
        free.pop();valid.append((i,slot))
        if len(valid)>s+win:_,p=valid.pop(s);free.append(p)
    assert (len(set(phases))==1) == (mode=='fixed')
    return [mode,constant_cell,checked,small.commits]


if __name__=='__main__':
    torch.set_num_threads(1)
    result=[exercise(mode,const) for mode in ('fixed','randphase') for const in (False,True)]
    path=Path(__file__).resolve().parents[2]/'outputs/lingbot_spatial_history'
    path.mkdir(parents=True,exist_ok=True)
    (path/'cpu_check.json').write_text(json.dumps(dict(passed=True,cases=result,
        checks='120 writes; native eight prefix anchors, exact specials retained beyond one dense page, post-prefix ring eviction, normalized weighted sampled-history attention vs direct native-coordinate computation and full dense equality when within-cell K/V is constant'),indent=2)+'\n')
    print(result)
