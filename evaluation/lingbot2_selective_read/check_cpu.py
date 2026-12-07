"""Independently decode the actual wrapper plans and compare logical token IDs."""
import torch
import flashinfer
import variant


class Recorder:
    def __init__(self, *args, **kwargs):
        pass

    def plan(self, qp, kp, pages, tail, *args, **kwargs):
        self.qp, self.kp, self.pages, self.tail = [value.tolist() for value in (qp,kp,pages,tail)]


flashinfer.BatchPrefillWithPagedKVCacheWrapper = Recorder
for name in ('commit_top4','always_top4','special_top4','sparse','special_all'):
    label = name
    cache = variant.PlannedCache(name, layers=1, heads=1, dim=2, patches=576, scale=8, window=64,
                                 capacity=130, device='cpu', offload_kv=False)
    # Each identity fits in 2 BF16 components. Non-commits deliberately use a
    # foreign index, so a leak of temporary state would fail the next oracle.
    for step in range(185):
        n=cache.count; persistent=(step<8 or step%3!=0); cache.persistent=persistent
        frame_id=n if persistent else 190
        cache.begin()
        block=torch.arange(581); tokens=torch.stack((torch.full_like(block,frame_id),block//3),dim=1).view(-1,1,2).bfloat16()
        cache.write(0,tokens,tokens)
        wrapper=cache.wrapper
        for j,(lo,hi) in enumerate(zip(wrapper.kp,wrapper.kp[1:])):
            p=wrapper.pages[lo:hi]
            actual=torch.cat([cache.pool[0,p[:-1],0].reshape(-1,2),cache.pool[0,p[-1],0,:wrapper.tail[j]].reshape(-1,2)])
            visible=[*range(min(n+1,8)),*range(max(8,n-63),n+1)]
            is_full=(n>=24 and (name=='always_top4' or name=='commit_top4' and persistent or name.startswith('special') and j==1))
            expected=[]
            for frame in visible:
                idx=torch.arange(5,581)
                if not is_full and 8<=frame<=n-16:
                    idx=idx.reshape(18,32)[::2,::2].flatten()
                expected.extend((frame_id if frame==n else frame,i//3) for i in idx.tolist())
            expected.extend((frame_id if frame==n else frame,i//3) for frame in range(n+1) for i in range(5))
            if not torch.equal(actual,torch.tensor(expected,dtype=torch.bfloat16)):
                raise AssertionError((label,step,j))
        if persistent:cache.commit()
        else:cache.rollback()
    print(name,'PASS',flush=True)
