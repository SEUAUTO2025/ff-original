"""CPU transaction equivalence for the separately corrected transient read view."""
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch
import json
import torch
from lingbot_map2.layers.flashinfer_cache import PagedKVCache
from future_values import OUT, install

def cache():
    p=object.__new__(PagedKVCache)
    p.layers,p.special,p.patches,p.heads,p.dim=3,2,5,2,5
    p.scale,p.window,p.patch_pages=1,2,4
    p.count=0
    p.dtype=torch.bfloat16
    p.offload_kv=False
    p.pending=None
    p.active=deque()
    p.free=[3,2,1,0]
    p.pool=[torch.zeros(9,2,5,2,5,dtype=torch.bfloat16) for _ in range(3)]
    def begin():
        p.pending={'page':p.free[-1],'active':[*p.active,(p.count,p.free[-1])],'written':set()}
    p.begin=begin
    return p


class Stream:
    def __init__(self,factory):
        self.make=factory
        self._paged=None
        self.camera=torch.zeros(1)

    def _online(self,signal,*,persistent):
        if self._paged is None:self._paged=self.make()
        p=self._paged;p.begin()
        rng=torch.Generator().manual_seed(abs(signal))
        x=self.camera
        try:
            for i in range(p.layers):
                k=torch.randn(7,2,5,generator=rng).bfloat16()
                v=(torch.randn(7,2,5,generator=rng)+x).bfloat16()
                p.write(i,k,v)
                if signal<0:raise ValueError('synthetic head failure')
                visible=[page for _,page in p.pending['active']]
                buf=p.pool[i]
                keys=buf[visible,0].reshape(-1,2,5)
                vals=buf[visible,1].reshape(-1,2,5)
                count=(p.count+1)*p.special
                sk=buf[p.patch_pages:,0].reshape(-1,2,5)[:count]
                sv=buf[p.patch_pages:,1].reshape(-1,2,5)[:count]
                weights=(torch.cat((keys,sk))*k[0]).float().sum(-1).softmax(0)
                x=(weights[...,None]*torch.cat((vals,sv)).float()).sum(0)
            if persistent:
                p.commit()
                self.camera=x.clone()
            return x
        finally:p.rollback()


def model(name,maps):
    m=SimpleNamespace(device='cpu',cache_factory=cache)
    m.create_stream=lambda :Stream(m.cache_factory)
    if name:
        with patch('future_values.fast_region.install',lambda *a:None),patch('torch.load',return_value=maps):
            install(m,name)
    return m.create_stream()


def same_active(p,q):
    assert list(p.active)==list(q.active) and p.count==q.count
    ids=[page for _,page in p.active]
    for a,b in zip(p.pool,q.pool):
        assert torch.equal(a[ids],b[ids])
        for kind in (0,1):
            assert torch.equal(a[p.patch_pages:,kind].reshape(-1,p.heads,p.dim)[:p.count*p.special],
                               b[p.patch_pages:,kind].reshape(-1,p.heads,p.dim)[:p.count*p.special])


def main():
    torch.set_num_threads(1);torch.manual_seed(9)
    maps={k:torch.randn(3,2,5,5)*.22 for k in ('response','token')}
    out={}
    for kind in maps:
        base=model(None,maps);read=model('read'+kind+'_035_384',maps);recursive=model(kind+'_035_384',maps)
        perms=0;nonperms=0
        for i,persist in enumerate([True,True,False,False,True,False,True,False,True,True,False,True,False]):
            signal=20+i; old=read.camera.clone()
            if not persist:
                original=[v.clone() for v in read._paged.pool]
                try:read._online(-signal,persistent=False)
                except ValueError:pass
                assert all(torch.equal(a,b) for a,b in zip(original,read._paged.pool))
            r=read._online(signal,persistent=persist);b=base._online(signal,persistent=persist)
            q=recursive._online(signal,persistent=persist)
            if persist:
                perms+=1;assert torch.equal(r,b) and torch.equal(read.camera,base.camera)
            else:
                nonperms+=1;assert torch.equal(read.camera,old)
                assert all(torch.equal(a,z) for a,z in zip(original,read._paged.pool))
                assert not torch.equal(r,b)
            same_active(read._paged,base._paged)
            if i==0:
                # Both views share the same first committed K/V before correction is applied to a later read.
                test_a=read._online(128,persistent=False);test_b=recursive._online(128,persistent=False)
                assert torch.equal(test_a,test_b)
        out[kind]={'bitwise_baseline_commits':perms,'transient_arrivals':nonperms,'injected_failures':nonperms,
                   'physical_page_eviction':True,'straddled_special_tail':True,'first_read_equal_to_recursive_correction':True}
    (OUT/'read_view_equivalence.json').write_text(json.dumps(out,indent=2))
    print(out)
if __name__=='__main__':main()
