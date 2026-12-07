"""GPU validation of stored K/V, window wraps, mode switches and FlashInfer attention."""
import json
from pathlib import Path
import sys
import torch
from cache import FastCache

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'acc-research/experiments/lingbot2_history'))
from caches import SpatialCache


@torch.inference_mode()
def main():
    torch.manual_seed(478)
    result=[]
    for recent, tile in [(16,(2,2)),(8,(2,2)),(16,(2,4))]:
        kw=dict(recent=recent,tile=tile,layers=1,heads=2,dim=64,patches=576,scale=8,
                window=64,capacity=115,device='cuda',offload_kv=False)
        original=SpatialCache('sample',retain_full_history=True,**kw)
        fast=FastCache(reorder=False,**kw)
        packed=FastCache(reorder=True,**kw)
        perm=torch.arange(576,device='cuda').view(18,32)
        perm=torch.cat([perm[y::tile[0],x::tile[1]].flatten() for y in range(tile[0]) for x in range(tile[1])])
        errors=[]
        for step in range(152):
            commit=step<8 or step%3!=1
            pair=torch.randn((2,2,581,64),device='cuda',dtype=torch.bfloat16)
            nat=[torch.cat((p[:,576:],p[:,:576]),1).transpose(0,1) for p in pair]
            for cache in [original,fast,packed]:
                cache.sampled_read= not commit
                cache.begin()
                if cache is original or step<8:
                    cache.write(0,*nat)
                else:
                    cache.write_packed(0,*[p.unsqueeze(0) for p in pair])
            for c in [fast,packed]:
                n=c.count;start=c.slot(n)*c.pages_per_frame
                for bank in range(2):
                    dense=c.pool[0,start:start+c.pages_per_frame,bank].reshape(576,2,64)
                    ref=nat[bank][5:]
                    if c.reorder:
                        ref=ref[perm]
                    torch.testing.assert_close(dense,ref,rtol=0,atol=0)
                    for i in range(5):
                        page,offset=divmod(n*5+i,c.page)
                        torch.testing.assert_close(c.pool[0,c.special_start+page,bank,offset],
                                                   nat[bank][i],rtol=0,atol=0)
            if step in (10,39,40,43,92,94,124,131,139,150):
                q=torch.randn(2,581,64,device='cuda',dtype=torch.bfloat16).transpose(0,1)
                ref=original.run(0,q);clone=fast.run(0,q);changed=packed.run(0,q)
                torch.testing.assert_close(ref,clone,rtol=0,atol=0)
                err=float((ref.float()-changed.float()).square().mean().sqrt()/ref.float().square().mean().sqrt())
                assert err < .01,err
                errors.append(err)
            for cache in (original,fast,packed):
                if commit:cache.commit()
                else:cache.rollback()
        result.append(dict(recent=recent,tile=tile,transactions=152,attention_probes=len(errors),
                           ordered_attention_exact=True,max_relative_rmse_packed=max(errors)))
        print(result[-1],flush=True)
    # Microbenchmark raw-projection to storage for a whole 24-layer frame.
    # Wall clock includes Python dispatch. Preloaded tensors keep this strictly
    # a write-path microbenchmark rather than a full-model FPS estimate.
    import time
    kw=dict(recent=16,tile=(2,2),layers=24,heads=16,dim=64,patches=576,scale=8,window=64,
            capacity=325,device='cuda',offload_kv=False)
    raw=torch.randn(2,1,16,581,64,device='cuda',dtype=torch.bfloat16)
    times={}
    for kind in ['original','ordered','packed']:
        cache=SpatialCache('sample',retain_full_history=True,**kw) if kind=='original' else FastCache(reorder=kind=='packed',**kw)
        cache.count=100
        def write():
            for layer in range(24):
                if kind=='original':
                    k,v=[torch.cat((p[:,:,576:],p[:,:,:576]),2)[0].transpose(0,1) for p in raw]
                    cache.write(layer,k,v)
                else:
                    cache.write_packed(layer,raw[0],raw[1])
        for _ in range(5):write()
        torch.cuda.synchronize()
        start=time.perf_counter()
        for _ in range(30):write()
        torch.cuda.synchronize()
        times[kind]=(time.perf_counter()-start)/30*1000
        del cache
    print('24-layer raw-to-cache milliseconds',times,flush=True)
    (ROOT/'evaluation/lingbot2_fast/write_benchmark.json').write_text(json.dumps(times,indent=2)+'\n')
    (ROOT/'evaluation/lingbot2_fast/validation.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
