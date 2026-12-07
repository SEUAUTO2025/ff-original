import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


def summarize(out):
    metrics = {}
    hashes = {}
    poses = {}
    infos = {v:read(out/v/'inference.json') for v in 'ABCD'}
    info = infos['A']
    mask = np.zeros(info['frames'],dtype=bool)
    mask[info['keyframes']] = True
    for tag in 'ABCD':
        assert infos[tag]['keyframes'] == info['keyframes']
        assert infos[tag]['frame_list_sha256'] == info['frame_list_sha256']
        folder = out/tag
        errors = np.load(folder/'pose_errors.npz')
        errs = errors['ate']
        hashes[tag] = read(folder/'commit_hashes.json')
        poses[tag] = np.load(folder/'poses_raw.npy')
        metrics[tag] = dict(read(folder/'metrics.json')['pose'],
                            commit_ate_m=rms(errs[mask]),transient_ate_m=rms(errs[~mask]),
                            compressed=infos[tag]['sampled_frames_with_aged_history'])
        edges = {}
        for left, right, name in [(True, True, 'commit_commit'), (True, False, 'commit_transient'),
                                  (False, True, 'transient_commit'), (False, False, 'transient_transient')]:
            keep = (mask[:-1] == left) & (mask[1:] == right)
            if keep.any():
                edges[name] = dict(n=int(keep.sum()), translation_rpe_m=rms(errors['rpe_translation'][keep]),
                                   rotation_rpe_deg=rms(errors['rpe_rotation_deg'][keep]))
        metrics[tag]['adjacent_edges'] = edges
    checks = {}
    for l,r in [('A','B'),('C','D')]:
        assert hashes[l].keys() == hashes[r].keys()
        checks[l+r] = dict(commit_pose_max_abs=float(np.max(abs(poses[l][mask]-poses[r][mask]))),
            hash_mismatches={field:sum(hashes[l][i][field]!=hashes[r][i][field] for i in hashes[l])
                             for field in ['depth','camera','patch','special']},
            hash_batches=len(hashes[l]))
    # Differences before alignment, scaled once by A's global scale.
    scale=read(out/'A'/'pose_alignment.json')['scale']
    distances={}
    for l,r in [('A','B'),('A','C'),('A','D'),('C','D')]:
        delta=np.linalg.norm(poses[l][:,:3,3]-poses[r][:,:3,3],axis=1)*scale
        distances[l+r]=dict(commit_rmse_m=rms(delta[mask]),transient_rmse_m=rms(delta[~mask]))
    result=dict(frames=int(mask.size),commits=int(mask.sum()),transients=int((~mask).sum()),
                metrics=metrics,commit_audit=checks,shared_coordinate_displacement=distances)
    dest=out/'summary.json'
    dest.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(dest.read_text())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    summarize(parser.parse_args().output)
