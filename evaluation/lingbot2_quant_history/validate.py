"""Validate storage/attention against exact BF16 and explicitly quantized GPU oracles."""
import gc,json
from pathlib import Path
import torch
from quant_cache import ROOT,QuantCache
from cache import FastCache


def oracle(x,idx):
    scale=(x.float().abs().amax(-1)/127).bfloat16()
    scale=torch.where(scale>0,scale,1.)
    q=(x.float()/scale[...,None].float()).round().clamp(-127,127).to(torch.int8)
    restored=(q.float()*scale[...,None].float()).bfloat16()
    restored[:,idx]=x[:,idx]
    return restored


def test(recent,tile):
    kw=dict(recent=recent,tile=tile,layers=1,heads=2,dim=64,patches=576,scale=8,window=64,
            capacity=120,device='cuda',offload_kv=False)
    cache=QuantCache(**kw)
    ref=FastCache(reorder=False,**kw)
    qr=torch.arange(576,device='cuda').view(18,32)[::tile[0],::tile[1]].flatten()
    full=[];quantized=[];sp=[]
    errs=[]
    for s in range(156):
        n=cache.count
        commit=s<8 or s%3!=1
        pair=torch.randn(2,581,2,64,device='cuda',dtype=torch.bfloat16)
        packed=[torch.cat((p[5:],p[:5])).transpose(0,1)[None] for p in pair]
        for c in [cache,ref]:
            c.sampled_read=not commit;c.begin()
            if s<8:c.write(0,*pair)
            else:c.write_packed(0,*packed)
        if cache.copy_map is not None:
            # Inspect every actual chronological page against an independent decoded history.
            store=cache.restore(0)[:len(cache.copy_map)]
            visible=[*range(min(n+1,8)),*range(max(8,n-63),n+1)]
            expected=[(pair[:,5:] if i==n else quantized[i] if 8<=i<=n-recent else full[i])
                      for i in visible]
            actual=store[:len(visible)*cache.gf].reshape(len(visible),cache.gf,2,cache.page,2,64)
            actual=actual.transpose(1,2).reshape(len(visible),2,576,2,64)
            torch.testing.assert_close(actual,torch.stack(expected),rtol=0,atol=0)
            old_sp=torch.cat([*sp,pair[:,:5]],1)
            actual=store[len(visible)*cache.gf:].transpose(0,1).reshape(2,-1,2,64)
            torch.testing.assert_close(actual[:,:old_sp.shape[1]],old_sp,rtol=0,atol=0)
        if s in (12,41,64,85,91,105,121,151):
            q=torch.randn((2,581,64),device='cuda',dtype=torch.bfloat16).transpose(0,1)
            out=cache.run(0,q); orig=ref.run(0,q)
            if not commit or n < 8+recent:torch.testing.assert_close(out,orig,rtol=0,atol=0)
            e=float((out-orig).float().norm()/orig.float().norm());errs.append(e)
        if commit:
            full.append(pair[:,5:].clone());quantized.append(oracle(pair[:,5:],qr));sp.append(pair[:,:5].clone())
            cache.commit();ref.commit()
        else:cache.rollback();ref.rollback()
    assert max(errs)<0.025,errs
    return dict(recent=recent,tile=tile,transactions=156,commits=cache.count,
                sparse_exact=True,quantized_context_exact=True,dense_max_relative_rmse=max(errs))


def memory():
    from lingbot_map2.layers.flashinfer_cache import PagedKVCache
    results={}
    kw=dict(layers=24,heads=16,dim=64,patches=576,scale=8,window=64,capacity=1024,device='cuda',offload_kv=False)
    for tag,cls,args in [('native',PagedKVCache,{}),('fast.bracket_se3',FastCache,dict(recent=16,tile=(2,2),reorder=False)),
                          ('quant.bracket_se3',QuantCache,dict(recent=16,tile=(2,2)))]:
        gc.collect();torch.cuda.empty_cache();before=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
        obj=cls(**kw,**args)
        results[tag]={'allocated_gib':(torch.cuda.memory_allocated()-before)/2**30,'peak_gib':(torch.cuda.max_memory_allocated()-before)/2**30}
        del obj
    return results


if __name__=='__main__':
    torch.manual_seed(77)
    results=[]
    for cfg in [(16,(2,2)),(8,(2,2)),(16,(2,4))]:
        results.append(test(*cfg));print(results[-1],flush=True)
    mem=memory();print(mem,flush=True)
    Path(__file__).with_name('validation.json').write_text(json.dumps(dict(validation=results,cache_allocation=mem),indent=2)+'\n')
