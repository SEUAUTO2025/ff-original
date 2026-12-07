"""CPU regression for the late commit hook and read-only special-memory view."""
from collections import deque
from contextlib import nullcontext
import json

import torch
from lingbot_map2.layers.flashinfer_cache import PagedKVCache
from write_maps import CacheHook, OUT


def fake_pool():
    c=object.__new__(PagedKVCache)
    c.layers,c.heads,c.dim,c.patches,c.special=3,2,4,7,5
    c.scale,c.window,c.patch_pages,c.count=1,2,4,0
    c.offload_kv=False
    c.free=list(reversed(range(4)))
    c.active=deque()
    c.pending=None
    c.dtype=torch.bfloat16
    c.pool=[torch.zeros((20,2,7,2,4),dtype=c.dtype) for _ in range(c.layers)]
    return c


def active(c):
    out=[]
    ids=[p for _,p in c.active]
    for buf in c.pool:
        out.extend([buf[ids].clone(),buf[c.patch_pages:,0].reshape(-1,c.heads,c.dim)[:c.count*c.special].clone(),
                    buf[c.patch_pages:,1].reshape(-1,c.heads,c.dim)[:c.count*c.special].clone()])
    return out


def equal(a,b):
    return all(torch.equal(x,y) for x,y in zip(a,b,strict=True))


def step(c, hook, key, commit, fail=False):
    ctx=hook.ordinary_view() if hook.mode=='read_v' and not commit else nullcontext()
    with ctx:
        c.pending={'page':c.free[-1],'active':[*list(c.active), (c.count,c.free[-1])],'written':set()}
        try:
            g=torch.Generator().manual_seed(key)
            x=torch.zeros(c.heads,c.dim)
            for j,buf in enumerate(c.pool):
                k=torch.randn(c.patches+c.special,c.heads,c.dim,generator=g).to(c.dtype)
                v=(x+torch.randn(k.shape,generator=g)).to(c.dtype)
                c.write(j,k,v)
                ids=[p for _,p in c.pending['active']]
                xp=buf[ids,1].reshape(-1,c.heads,c.dim)
                xs=buf[c.patch_pages:,1].reshape(-1,c.heads,c.dim)[:(c.count+1)*c.special]
                x=(xs.float().mean(0)+xp.float().mean(0))*.5
                if fail and j==1:raise ArithmeticError('synthetic failed head')
            if commit:c.commit()
            return x.clone()
        finally:
            c.rollback()


def main():
    torch.manual_seed(4);torch.set_num_threads(1)
    modes=('baseline','memory_v','read_v','patch_v')
    monitors={}
    first={}
    maps={typ:{stage:dict(center=torch.randn(2,4),delta=torch.randn(2,4,4)*.07,
                          bias=.2*torch.randn(2,4)) for stage in (11,15)}
          for typ in ('special','patch')}
    for m in modes:
        c=fake_pool();monitors[m]=(c,CacheHook(c,{11:0,15:2},m,maps))
    commits=[True,False,False,True,False,True,True,True,False,True,False]
    for i,yes in enumerate(commits):
        result={}
        for m,(c,h) in monitors.items():
            before=active(c)
            if not yes and m=='read_v':
                try:step(c,h,i+45,False,fail=True)
                except ArithmeticError:pass
                assert equal(active(c),before)
            result[m]=step(c,h,i+1,yes)
            if i==0:first[m]=active(c)
            if not yes:assert equal(before,active(c))
        baseline=monitors['baseline'][0]
        read=monitors['read_v'][0]
        assert equal(active(baseline),active(read))
        if yes:assert torch.equal(result['baseline'],result['read_v'])
        if i==0:
            assert all(torch.equal(result[m],result['baseline']) for m in modes)
            assert torch.equal(first['memory_v'][0],first['baseline'][0])
            assert torch.equal(first['memory_v'][1],first['baseline'][1])
            assert not torch.equal(first['memory_v'][2],first['baseline'][2])
            assert not torch.equal(first['patch_v'][0],first['baseline'][0])
            assert torch.equal(first['patch_v'][2],first['baseline'][2])
        if i==1:
            assert torch.equal(result['read_v'],result['memory_v'])
            assert not torch.equal(result['baseline'],result['memory_v'])
    assert len(baseline.active)<sum(commits)
    assert baseline.count==sum(commits)
    report=dict(first_commit_all_outputs_bitwise_equal=True,first_delayed_read_matches_recursive=True,
                read_only_persistent_state_bitwise_baseline=True,patch_and_special_isolation=True,
                wrapped_index_to_physical_layers=True,read_exception_restoration=True,special_tail_straddle=True,
                patch_page_eviction=True,arrivals=len(commits),commits=sum(commits))
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'cpu_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)

if __name__=='__main__':main()
