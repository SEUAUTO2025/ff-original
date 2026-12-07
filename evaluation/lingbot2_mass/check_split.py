"""Verify group coverage, LSE units, and weighted attention versus FP32 and prior FA2."""
import math
import json
from pathlib import Path

import numpy as np
import torch

from plugin import MassCache, jit_args, ROOT
from optimized import FusedMassCache,SplitCache


def rms(x):
    return float(x.float().square().mean().sqrt())


@torch.inference_mode()
def main():
    torch.manual_seed(24)
    head,dim=2,64
    kw=dict(layers=1,heads=head,dim=dim,patches=576,scale=8,window=64,capacity=100,
            device='cuda',offload_kv=False)
    split=SplitCache(4,(2,2),**kw)
    fast=FusedMassCache(4,(2,2),make_args=jit_args,**kw)
    slow=MassCache(4,(2,2),**kw)
    cases=[]
    ids=torch.tensor([0,1,28,289,580],device='cuda')
    commits=[]
    for step in range(101):
        keep=step<8 or step%5!=1
        n=len(commits)
        kv=torch.randn(2,581,head,dim,device='cuda',dtype=torch.bfloat16)
        for c in [split,fast,slow]:
            c.begin();c.write(0,*kv)
        if step in (8,27,29,33,79,92,97,99):
            q=torch.randn(head,581,dim,device='cuda',dtype=torch.bfloat16).transpose(0,1)
            out=split.run(0,q).clone()
            linked=fast.run(0,q).clone()
            prior=slow.run(0,q).clone()
            fast_rel=rms(linked-prior)/rms(prior)
            fast_max=float((linked.float()-prior.float()).abs().max())
            assert fast_rel < .01 and fast_max < .005,(step,fast_rel,fast_max)
            history=commits+[kv]
            window=range(max(8,n-63),n+1)
            dense=[*range(min(8,n+1)),*(i for i in window if i>n-16)]
            old=[i for i in window if i<=n-16]
            dense_kv=torch.cat([history[i][:,5:] for i in dense]+[x[:,:5] for x in history],dim=1)
            q0=q[ids].transpose(0,1).float()
            dn=q0@dense_kv[0].transpose(0,1).float().transpose(-1,-2)/math.sqrt(dim)
            max_lse_abs = 0.
            if old:
                okv=torch.cat([x[:,5:].reshape(2,18,32,head,dim)[:,::2,::2].reshape(2,-1,head,dim)
                               for x in (history[i] for i in old)],dim=1)
                old_logits=q0@okv[0].transpose(0,1).float().transpose(-1,-2)/math.sqrt(dim)
                # FA2 returns log2(sum(exp(dot/sqrt(d)))), verified separately for each group.
                for lse,scores in [(split.lse_native,dn),(split.lse_old,old_logits)]:
                    target_lse = scores.logsumexp(-1).T/math.log(2)
                    max_lse_abs = max(max_lse_abs,float((lse[ids]-target_lse).abs().max()))
                    # The compiled FA2 kernel and the float32 reference have
                    # different arithmetic, but the log bases differ by ~30%.
                    torch.testing.assert_close(lse[ids],target_lse,rtol=0,atol=.004)
                scores=torch.cat([dn,old_logits+math.log(4)],-1)
                vals=torch.cat([dense_kv[1],okv[1]],0)
            else:
                scores=dn; vals=dense_kv[1]
            ref=(scores.softmax(-1)@vals.transpose(0,1).float()).transpose(0,1)
            rel=rms(out[ids]-ref)/rms(ref);delta=rms(out-prior)/rms(prior)
            assert rel<.015 and delta<.015,(rel,delta)
            cases.append(dict(step=step,count=n,old_groups=len(old),kept=keep,
                              split_relative_rmse_fp32=rel,split_relative_rmse_prior=delta,
                              relative_rmse_fast_prior=fast_rel,max_lse_absolute_error=max_lse_abs,max_abs_fast_prior=fast_max,checked_split_lse=bool(old)))
        if keep:commits.append(kv)
        for c in [split,fast,slow]:
            if keep:c.commit()
            else:c.rollback()
    dest=ROOT/'outputs/lingbot2_mass/split_check.json';dest.write_text(json.dumps(cases,indent=2)+'\n')
    print(dest, 'max_split_rel_rmse_fp32',max(r['split_relative_rmse_fp32'] for r in cases),flush=True)


if __name__=='__main__':main()
