"""Fit only new temporal maps on exactly the original calibration training clips."""
import json
from pathlib import Path
import sys

import torch

from placement import ROOT, OUT, schedules

sys.path.insert(0, str(ROOT / 'evaluation/lingbot2_target_speed'))
import fit_differential as old


def main():
    torch.set_num_threads(4)
    info = json.loads((old.SOURCE/'manifest.json').read_text())
    records = info['calibration']
    holdout = set(map(tuple, info['ridge_holdout_scenes']))
    train = [i for i, r in enumerate(records) if (r['dataset'], r['scene']) not in holdout]
    audit = json.loads((old.OUT/'teacher_audit.json').read_text())
    if audit['training_clips'] != train or audit['rank'] != 64:
        raise RuntimeError('Legacy calibration configuration changed')
    by_clip = old.dataset_balancing(records, train)
    prior = torch.load(old.OUT/'maps.pt', map_location='cpu', weights_only=True)
    spans = sorted({span for layout in schedules().values() for span in layout})
    new = [span for span in spans if not all((*span, role,'temporal') in prior for role in old.ROLES)]
    fitted = {(*span, role, 'temporal'): prior[(*span, role, 'temporal')]
              for span in spans if span not in new for role in old.ROLES}
    print(f'Calibration clips: {len(train)}, held out: {len(records)-len(train)}; calibrated intervals: {new}', flush=True)
    # Input covariance is shared by intervals starting at the same stage.
    starts = sorted({a for a, _ in new})
    xx = {(a, role): torch.zeros(352, 352, dtype=torch.double) for a in starts for role in old.ROLES}
    xy = {(a, b, role): torch.zeros(352, 1024, dtype=torch.double)
          for a, b in new for role in old.ROLES}
    for num, i in enumerate(train, 1):
        h = old.read_state(i)
        for a in starts:
            x, anchor = h[a, old.TARGET], h[a, old.ANCHOR]
            designs = {}
            for role in old.ROLES:
                feat = old.design(x, anchor, role, 'temporal').reshape(-1, 352).double()
                weight = by_clip[i] / len(feat)
                xx[a, role].addmm_(feat.T, feat, alpha=weight)
                designs[role] = (feat, weight)
            for start, b in new:
                if start != a:
                    continue
                d = h[b+1, old.TARGET] - x
                d0 = h[b+1, old.ANCHOR] - anchor
                for role, sl in old.ROLES.items():
                    target = (d-d0)[:, sl].reshape(-1, 1024).double()
                    feat, weight = designs[role]
                    xy[a,b,role].addmm_(feat.T, target, alpha=weight)
        if num % 20 == 0:
            print(f'Accumulated {num}/{len(train)}', flush=True)
    for (a, b, role), moment in xy.items():
        fitted[a, b, role, 'temporal'] = old.lowrank(xx[a, role], moment)
    if len(fitted) != len(spans)*len(old.ROLES):
        raise RuntimeError('Incomplete maps')
    for left, right in fitted.values():
        if left.shape != (352,64) or right.shape != (64,1024) or not (left.isfinite().all() and right.isfinite().all()):
            raise RuntimeError('Invalid temporal map')
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT/'maps.pt'
    tmp = target.with_suffix('.pt.tmp')
    torch.save(fitted, tmp)
    tmp.replace(target)
    print(f'Saved {len(fitted)} role maps ({len(new)} newly fitted intervals, {len(spans)-len(new)} reused) to {target}', flush=True)


if __name__ == '__main__':
    main()
