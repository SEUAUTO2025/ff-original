"""Check no-bias parity and the compensated output against dense fp32 softmax."""
from pathlib import Path
import json
import math
import torch
import flashinfer
from plugin import jit_args, ROOT


def main():
    torch.manual_seed(14)
    dim, heads = 64, 4
    reports = []
    for page_size, multiplier in [(144,4), (72,8)]:
        q = torch.randn(581, heads, dim, device='cuda', dtype=torch.bfloat16)
        last = 67
        first = 4608 // page_size
        pages = first + 4 + 2
        pool = torch.randn(pages,2,page_size,heads,dim, device='cuda',dtype=torch.bfloat16)
        ids = torch.randperm(pages,device='cuda',dtype=torch.int32)
        k, v = pool[ids.long()].unbind(1)
        end = (pages-1)*page_size + last
        k, v = (t.flatten(0,1)[:end].float().transpose(0,1) for t in (k,v))
        logits = q.float().transpose(0,1) @ k.transpose(-1,-2) / math.sqrt(dim)
        ws = torch.empty(64<<20,device='cuda',dtype=torch.uint8)
        native = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws,kv_layout='NHD',backend='fa2')
        mass = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws,kv_layout='NHD',backend='fa2',jit_args=jit_args(dim))
        def t(xs): return torch.tensor(xs,device='cuda',dtype=torch.int32)
        for wrapper in (native,mass):
            wrapper.plan(t([0,581]), t([0,pages]),ids,t([last]),heads,heads,dim,page_size,q_data_type=q.dtype,kv_data_type=q.dtype)
        default = native.run(q,pool)
        zero = mass.run(q,pool,4608,4608+4*page_size,0.,dim**-.5)
        corrected = mass.run(q,pool,4608,4608+4*page_size,math.sqrt(dim)*math.log(multiplier),dim**-.5)
        logits[:,:,4608:4608+4*page_size] += math.log(multiplier)
        ref=(logits.softmax(-1) @ v).transpose(0,1)
        def rmse(a,b): return float((a.float()-b.float()).square().mean().sqrt())
        row=dict(tile_area=multiplier,no_bias_max=float((zero.float()-default.float()).abs().max()),
                 rmse_native_to_reference=rmse(default,ref),rmse_compensated=rmse(corrected,ref),
                 max_abs_reference=float((ref-corrected.float()).abs().max()))
        assert row['no_bias_max']==0 and row['rmse_compensated'] < 0.1*row['rmse_native_to_reference'] and row['max_abs_reference']<.004, row
        reports.append(row)
    dest=ROOT/'outputs/lingbot2_mass/kernel_check.json'; dest.write_text(json.dumps(reports,indent=2)+'\n'); print(reports)

if __name__=='__main__': main()
