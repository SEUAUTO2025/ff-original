"""Synchronized, uninstrumented full-resolution timing across real contiguous arrivals."""
import gc
import time

import numpy as np
import torch

from cross_run import ARCHIVE, OUT, atomic_npz, cases, features, identical, load_layouts, metadata, name, pack


def run(model,args):
    layouts=[()]+load_layouts(args)
    output=args.timing_out if args.timing_out else OUT
    for split,scene,start,_ in cases(args):
        folder,meta,m,ids,keys,chosen=metadata(scene)
        archive=np.load(folder/'poses.npy')
        with np.load(folder/'depth_samples.npz') as z:
            archived_dense={p:z[p] for p in ('depth','intrinsics','confidence')}
        print('timing start',scene,flush=True)
        labels=[name(arm) for arm in layouts]
        for rep in range(2):
            dest=output/'timing'/scene/f'rep{rep}.npz'
            if dest.is_file():
                with np.load(dest) as z:
                    if list(z['arms'])==labels and np.array_equal(z['ids'],ids):
                        continue
            order=np.arange(len(layouts))
            if rep: order=order[::-1]
            all_seconds=np.zeros((len(ids),len(layouts)),dtype=float)
            warm_ids=range(meta['warmup_start'],start)
            for j in order:
                arm=layouts[j]
                route=frozenset(arm)
                rows=[]
                with model.create_stream(output_device='cuda') as st:
                    # Replay each of the 64 prior arrivals under the same policy, outside the timer.
                    # Thus each branch pays for its own post-commit cache plan during measurement.
                    for warm_step,i in enumerate(warm_ids):
                        x=model.prepare(m['images'][i]).to('cuda')
                        if i in keys: st.online(x,persistent=True)
                        else: features(st,x,route)
                        if warm_step in (7,10,31):
                            # Capture-time Python GC need not rescan immutable model/compiler objects.
                            gc.freeze()
                    for k,rid in enumerate(ids):
                        x=model.prepare(m['images'][rid]).to('cuda')
                        torch.cuda.synchronize()
                        begin=time.perf_counter()
                        if rid in keys:
                            pred=st.online(x,persistent=True)
                        else:
                            pred=features(st,x,route)
                        torch.cuda.synchronize()
                        all_seconds[k,j]=time.perf_counter()-begin
                        # Snapshots and sanity checks happen outside both timed endpoints.
                        sample=pack(pred)
                        rows.append(sample)
                        if not arm or rid in keys:
                            identical(sample,{'poses':archive[k:k+1],**{p:v[k:k+1] for p,v in archived_dense.items()}})
                outdir=output/'runs/dense'/scene
                arrays={p:np.concatenate([v[p] for v in rows]) for p in ('poses','intrinsics')}
                if scene.startswith('7scenes/'): arrays['depth']=np.concatenate([v['depth'] for v in rows])
                dense=outdir/(name(arm)+'.npz')
                if rep and dense.is_file():
                    with np.load(dense) as old:
                        for p,v in arrays.items(): assert np.array_equal(v,old[p]),(scene,name(arm),p)
                else:
                    atomic_npz(dense,ids=ids,blocks=np.asarray(arm,dtype=int),**arrays)
                print('timing arm',scene,rep,name(arm),'FPS',round(len(ids)/all_seconds[:,j].sum(),2),flush=True)
                # activate() installs closures on each paged cache. Stream.close drops
                # the stream's owner reference; release its self-cycle between arms.
                # All cleanup lies outside every measured wall-clock interval.
                gc.unfreeze()
                gc.collect()
                torch.cuda.empty_cache()
                gc.freeze()
            atomic_npz(dest,ids=ids,arms=np.asarray(labels),order=order,seconds=all_seconds,keys=np.isin(ids,list(keys)))
        print('timing finished',scene,flush=True)
