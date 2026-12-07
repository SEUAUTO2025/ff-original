"""Diagnose complementarity of predictions from successive views on the *archived* 1/8 grid."""
import json

import numpy as np
from score import ARCHIVE, OUT, SCENES, read


def warp(z, valid, K, source_pose, dest_K, dest_pose, uv):
    points = (uv[valid] @ np.linalg.inv(K).T) * z[valid, None]
    relative = np.linalg.solve(dest_pose, source_pose)
    points = points @ relative[:3, :3].T + relative[:3, 3]
    proj = points @ dest_K.T
    pixel = np.rint((proj[:, :2] / proj[:, 2:] - 4) / 8).astype(int)
    x, y = pixel.T
    ok = (points[:, 2] > 0) & (x >= 0) & (x < 64) & (y >= 0) & (y < 36)
    result = np.full(36*64, np.inf)
    np.minimum.at(result, y[ok]*64 + x[ok], points[ok, 2])
    return result.reshape(36, 64)


def main():
    base = json.loads((OUT/'archive_scores.json').read_text())['per_scene']
    results = {}
    for scene in SCENES:
        m = read(ARCHIVE/'ling'/scene/'matching.npz')
        f = read(ARCHIVE/'ling'/scene/'full.npz')
        gt = read(ARCHIVE/'geometry'/(scene+'.npz'))
        uv = np.stack([gt['x'], gt['y'], np.ones_like(gt['x'])], axis=-1).reshape(-1, 3)
        scale = base[scene]['matching']['scale']
        counts = np.zeros(6, dtype=int)
        for i in range(1, len(gt['ids'])):
            j = i - 1
            if not (m['tracked'][j] and m['tracked'][i] and m['anchor_ids'][j] == m['anchor_ids'][i]):
                continue
            selected = (m['conf'][i] <= 0) & (gt['mask'][i] == 2)
            def passed(src):
                z = warp(src['z'][j].ravel(), src['conf'][j].ravel() > 0, m['K'][j],
                         m['pose'][j], m['K'][i], m['pose'][i], uv)
                return np.abs(scale*z - gt['depth'][i]) <= .05
            current = np.abs(scale*f['z'][i] - gt['depth'][i]) <= .05
            previous = passed(f)
            cheap = passed(m)
            for k, mask in enumerate((selected, cheap, current, previous, previous & ~current, current & ~previous)):
                counts[k] += (selected & mask).sum()
        names = ('rays','previous_cheap_hits','current_full_hits','previous_full_hits','previous_only','current_only')
        results[scene] = dict(zip(names, map(int, counts)))
    (OUT/'source_audit.json').write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
