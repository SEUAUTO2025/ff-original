"""Mutually exclusive CUDA event ranges and a separate uninstrumented wall-clock pass."""
import gc
import json
import math
import statistics
import time
from contextlib import ExitStack

import torch

CATEGORIES = ('encoder','frame_blocks','global_prepare','global_attention','global_kv_write',
              'global_finish','camera_head','depth_head','temporal_reuse')


class Observer:
    def __init__(self):
        # 24 calls per repeated block. Allocate and initialize before measuring a frame.
        self.pool = {label: [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                             for _ in range(24 if label.startswith('global_') or label=='frame_blocks' else 8)]
                     for label in CATEGORIES}
        for group in self.pool.values():
            for begin,end in group:
                begin.record()
                end.record()
        torch.cuda.synchronize()
        self.reset()

    def reset(self):
        self.count = {label:0 for label in CATEGORIES}

    def wrap(self, fn, category):
        def wrapped(*args, **kwargs):
            idx = self.count[category]
            self.count[category] += 1
            begin,end = self.pool[category][idx]
            begin.record()
            result = fn(*args, **kwargs)
            end.record()
            return result
        return wrapped

    def install(self, model, stream, stack):
        def replace(obj, name, category):
            old = getattr(obj,name)
            setattr(obj,name,self.wrap(old,category))
            stack.callback(setattr,obj,name,old)
        agg = model._native.aggregator
        replace(agg.patch_embed, 'forward', 'encoder')
        for block in agg.frame_blocks:
            replace(block, 'forward', 'frame_blocks')
        for module,label in [(model._native.camera_head,'camera_head'),(model._native.depth_head,'depth_head')]:
            replace(module,'forward',label)
        compiled = model._compiled
        model._compiled = [(self.wrap(before,'global_prepare'), self.wrap(after,'global_finish')) for before,after in compiled]
        stack.callback(setattr,model,'_compiled',compiled)
        replace(stream._paged,'write_packed','global_kv_write')
        replace(stream._paged,'run','global_attention')
        if hasattr(stream,'stage_transfer'):
            replace(stream.stage_transfer,'predict','temporal_reuse')

    def values(self):
        return {cat:sum(a.elapsed_time(b) for a,b in self.pool[cat][:n]) for cat,n in self.count.items()}


def measure(model, paths, keys, start, warm, profile):
    gc.collect()
    results=[]
    with model.create_stream(output_device='cuda') as stream, ExitStack() as cleanup:
        for j,path in enumerate(paths):
            rid = start-warm+j
            persistent = j<8 or rid in keys
            x = model.prepare(path).to('cuda')
            torch.cuda.synchronize()
            if j==warm and profile:
                obs = Observer()
                obs.install(model,stream,cleanup)
                gpu_start = torch.cuda.Event(enable_timing=True)
                gpu_end = torch.cuda.Event(enable_timing=True)
                gpu_start.record()
                gpu_end.record()
                torch.cuda.synchronize()
            count = stream.frame_count
            if profile and j>=warm:
                obs.reset()
                gpu_start.record()
            before = time.perf_counter()
            pred = stream.online(x,persistent=persistent)
            if profile and j>=warm:
                gpu_end.record()
            torch.cuda.synchronize()
            wall = (time.perf_counter()-before)*1000
            if j<warm:
                continue
            assert pred['depth'].numel()==512*288 and pred['poses_c2w'].numel()==16
            row = dict(frame=rid,role='key' if persistent else 'read',previous_commits=count,wall_ms=wall)
            if profile:
                parts = obs.values()
                total = gpu_start.elapsed_time(gpu_end)
                parts['other'] = total-sum(parts.values())
                assert obs.count['global_attention']==(18 if hasattr(stream,'stage_transfer') and not persistent else 24)
                row.update(cuda_ms=total,components_ms=parts)
            results.append(row)
    return results


def assemble(out):
    cases = {}
    for file in sorted(out.glob('*_wall.json')):
        raw = json.loads(file.read_text())
        timed = json.loads(file.with_name(file.name.replace('_wall.json','_components.json')).read_text())
        assert [r['frame'] for r in raw['rows']] == [r['frame'] for r in timed['rows']]
        result = {}
        for role in ('all','key','read'):
            free = [r for r in raw['rows'] if role=='all' or r['role']==role]
            prof = [r for r in timed['rows'] if role=='all' or r['role']==role]
            avg = lambda values: statistics.mean(values)
            result[role] = dict(count=len(free),mean_previous_commits=avg(r['previous_commits'] for r in free),
                                wall_ms=avg(r['wall_ms'] for r in free),profiled_wall_ms=avg(r['wall_ms'] for r in prof),
                                profiled_cuda_ms=avg(r['cuda_ms'] for r in prof),
                                parts_ms={c:avg(r['components_ms'][c] for r in prof) for c in prof[0]['components_ms']})
        cases[raw['scene']+' '+raw['policy']] = result
    (out/'summary.json').write_text(json.dumps(cases,indent=2))
