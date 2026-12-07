"""Offline diagnostic: image-plane sensitivity to a 5 cm error, on evaluated novel rays."""
import argparse
import json
import numpy as np
from score import ARCHIVE, OUT, SCENES, read


def displacement(depth, uv, K, source_K, source_from_cur, scale):
    rays = uv @ np.linalg.inv(K).T
    def project(z):
        p = (rays*z[:,None]) @ source_from_cur[:3,:3].T + scale*source_from_cur[:3,3]
        image = p @ source_K.T
        xy = image[:,:2] / np.maximum(image[:,2:], 1e-9)
        valid = (p[:,2] > 0) & (xy[:,0]>=0) & (xy[:,1]>=0) & (xy[:,0]<512) & (xy[:,1]<288)
        return xy, valid
    p0, ok0 = project(depth)
    p1, ok1 = project(depth+.05)
    good = ok0 & ok1
    return np.linalg.norm(p1[good] - p0[good],axis=1)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--live',action='store_true')
    live=ap.parse_args().live
    scores=json.loads((OUT/('live_scores.json' if live else 'archive_scores.json')).read_text())['per_scene']
    result={}
    for scene in SCENES:
        gt=read(ARCHIVE/'geometry'/(scene+'.npz'))
        if live:
            m=read(OUT/'live'/scene/'pair.npz')
            selected=m['repair'].astype(bool)
        else:
            m=read(ARCHIVE/'ling'/scene/'matching.npz')
            selected=m['conf']<=0
        uv=np.stack([gt['x'],gt['y'],np.ones_like(gt['x'])],axis=-1)
        ds=[]
        for i in range(1,len(m['ids'])):
            mask=(gt['mask'][i]==2) & selected[i]
            if not m['tracked'][i] or not mask.any():
                continue
            T=np.linalg.solve(m['pose'][i-1],m['pose'][i])
            ds.append(displacement(gt['depth'][i][mask],uv[mask],m['K'][i],m['K'][i-1],T,scores[scene]['matching']['scale']))
        a=np.concatenate(ds)
        result[scene]=dict(n=len(a),median_px=float(np.median(a)),p90_px=float(np.quantile(a,.9)),
                           frac_under_one_pixel=float(np.mean(a<1)))
    fname='live_parallax.json' if live else 'archive_parallax.json'
    (OUT/fname).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
