"""Offline, common per-sequence quality scoring with steady-state online timing."""
from pathlib import Path
import json
import numpy as np
import ceiling
from score_common import OUT, load_gt, read, render, score


def timing(folder, mode, model):
    files = sorted(folder.glob(f'{mode}.r*.json'))
    if model == 'ling':
        prewarmed = [p for p in files if int(p.stem.split('.r')[-1]) >= 2]
        files = prewarmed or [p for p in files if p.stem.endswith('.r1')] or files
    data = [json.loads(p.read_text()) for p in files]
    if not data:
        return {}
    fps = [v['fps'] for v in data]
    return dict(fps=len(fps)/sum(1/f for f in fps), repeat_fps=fps,
                p95_ms=float(np.mean([v['p95_ms'] for v in data])),
                timing=','.join(p.name for p in files))


def run():
    for model in ('ling', 'abot'):
        rows, oracles = [], []
        folder = OUT/model
        for c in json.loads((OUT/'geometry/selection.json').read_text())['chosen']:
            scene, start = c['scene'], c['start']
            clip = folder/f'{scene}_{start}'
            ref, match = clip/'full.npz', clip/'matching.npz'
            if not ref.exists():
                continue
            full, gt = read(ref), load_gt(scene, start)
            files = sorted(p for p in clip.glob('*.npz') if p.stem!='warm')
            for p in files:
                row = score(p, full, gt, scene, start)
                row.update(timing(clip, p.stem, model))
                rows.append(row)
                if p not in (match, ref) and p.stem != 'key4' and match.exists():
                    oracle = ceiling.run(p, match, ref, gt, scene, start, row)
                    oracles.append(dict(scene=scene,policy=p.stem,**oracle))
        if rows:
            render(rows, model)
        if oracles:
            (folder/'ceiling.json').write_text(json.dumps(oracles,indent=2,allow_nan=False))


if __name__=='__main__':
    run()
