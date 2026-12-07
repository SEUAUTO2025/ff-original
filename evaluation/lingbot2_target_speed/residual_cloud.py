"""Recompute ordinary-frame AbsRel and whole-clip F1 for the Office-chosen residual, without running the model."""
import json
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from common_keyframe_alignment import OUT, keyframe_reference
from residual_direction import REPORT, SCENES, truth_for
from score import sim3, transform, cloud_metrics
from score_clip import sampled_pixels, backproject, centroids


@lru_cache(maxsize=None)
def reference(split, scene):
    meta, manifest, raw, gt, _, commits, _ = keyframe_reference(split, '7scenes/'+scene)
    offsets = np.arange(len(raw))
    sampled = (offsets%4)==((offsets//4)%4)
    truth = truth_for(manifest,raw[sampled])
    x,y,u,v = sampled_pixels()
    valid = truth>0
    k = np.array([[525.,0.,320.],[0.,525.,240.],[0.,0.,1.]])
    result = centroids([backproject(u[mask],v[mask],z[mask],k,cam)
                        for mask,z,cam in zip(valid,truth,gt[sampled])])
    return gt,commits,sampled,truth,valid,result


def measure(split, scene, method, alpha):
    gt, commits, sampled, truth, valid, cloud = reference(split,scene)
    folder = OUT/split/method/'7scenes'/scene
    poses = np.load(folder/'poses.npy').astype('float64')
    scale,rot,t = sim3(poses[commits,:3,3],gt[commits,:3,3])
    aligned = poses[sampled].copy()
    aligned[:,:3,3] = transform(aligned[:,:3,3],scale,rot,t)
    aligned[:,:3,:3] = rot@Rotation.from_matrix(aligned[:,:3,:3]).as_matrix()
    with np.load(folder/'depth_samples.npz') as a:
        z = a['same_pass_coarse'].astype('float64')
        residual = np.log(a['depth'].astype('float64')/z)
        ks = a['intrinsics']
    z *= scale
    x,y,_,_ = sampled_pixels()
    ordinary = valid & (~commits[sampled])[:,None,None]
    results = {}
    for coef in (0.,1.,alpha):
        if str(coef) in results:
            continue
        d=z*np.exp(coef*residual)
        point=centroids([backproject(x[m],y[m],dep[m],k,cam) for m,dep,k,cam in zip(valid,d,ks,aligned)])
        metric=cloud_metrics(point,cloud)
        results[str(coef)]=dict(f1_05=float(metric['f1_05_percent']),
                                 ordinary_absrel_pct=float(100*np.mean(abs(d[ordinary]-truth[ordinary])/truth[ordinary])))
    return results


if __name__=='__main__':
    path=REPORT/'residual_cloud.json'
    old=json.loads(path.read_text()) if path.is_file() else {}
    directions=json.loads((REPORT/'residual_direction.json').read_text())['families']
    splits={scene:split for split,scene in SCENES}
    for mechanism in ('post_dino','post_rgb'):
        data=directions[mechanism]
        if 'frozen_alpha' not in data:continue
        a=data['frozen_alpha']
        for method,scenes in data['results'].items():
            group=old.setdefault(f'{mechanism}_{method}_alpha{a}',{})
            for scene in scenes:
                if scene not in group:
                    group[scene]=measure(splits[scene],scene,method,a)
                    print(method,scene,group[scene],flush=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(old,indent=2)+'\n')
    tmp.replace(path)
