"""Compare full per-frame predictions on the six frozen windows without measuring runtime."""
import argparse
import csv
import gc
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch

from quality_config import ROOT, OUT, CUTS, configure_base, fingerprint
sys.path.insert(0, str(ROOT / 'experiments/lingbot_prune_correction'))
from stream_geo import OUT as ARCHIVE, keys, records, token_mode_rec, save
from stream_eval import ground_truth
from campaign_stream import PrunedStream
from metrics import geometry_metrics, pose_metrics
from lingbot_map2 import load_model


def atomic_npy(path, array):
    tmp = path.with_suffix('.tmp.npy')
    np.save(tmp, array)
    tmp.replace(path)


def grouped_pose_metrics(raw, gt, commits, full):
    from scipy.spatial.transform import Rotation
    p = np.array(raw, dtype=np.float64, copy=True)
    g = np.array(gt, dtype=np.float64, copy=True)
    for data in (p,g):
        data[:,:3,:3] = Rotation.from_matrix(data[:,:3,:3]).as_matrix()
    x, y = p[:,:3,3], g[:,:3,3]
    xc, yc = x-x.mean(0), y-y.mean(0)
    u, singular, vt = np.linalg.svd(yc.T@xc/len(x))
    sign = np.ones(3)
    sign[-1] = np.linalg.det(u@vt)
    rot = (u*sign)@vt
    scale = np.sum(singular*sign)/max(np.mean(np.sum(xc*xc,axis=1)),1e-15)
    p[:,:3,3] = scale*xc@rot.T+y.mean(0)
    p[:,:3,:3] = rot@p[:,:3,:3]
    dp = np.linalg.inv(p[:-1])@p[1:]
    dg = np.linalg.inv(g[:-1])@g[1:]
    delta = np.linalg.inv(dg)@dp
    squared = {'ate':np.sum((p[:,:3,3]-g[:,:3,3])**2,axis=1),
               'rpe_t':np.sum(delta[:,:3,3]**2,axis=1),
               'rpe_r':np.rad2deg(Rotation.from_matrix(delta[:,:3,:3]).magnitude())**2}
    summary = {}
    for key,values in squared.items():
        assert np.isclose(np.sqrt(values.mean()),full[key],rtol=1e-7,atol=1e-10)
        mask = commits if key=='ate' else commits[1:]
        for label,chosen in (('commit',mask),('ordinary',~mask)):
            if chosen.any():
                summary[label+'_'+key] = float(np.sqrt(values[chosen].mean()))
    return summary


def open_arm(model, arm, budget):
    weights = configure_base(model, budget)
    ctrl = None
    if arm in ('edge','edge_shuffle'):
        file = OUT/'edge'/('paired.pt' if arm=='edge' else 'shuffled.pt')
        matrix = torch.load(file,weights_only=True,map_location=model.device)
        assert len(matrix)==1 and matrix[0].shape==(1024,1024)
        model.pruning_maps[10] = matrix
        weights.append(fingerprint(file))
    if arm in ('last', 'off', 'lag2'):
        from history_map import install_history
        ctrl = install_history(model, mode=arm, stage=10)
        weights.append(fingerprint(OUT/'history/map.pt'))
    if arm in ('memory', 'read', 'patch'):
        from write_maps import make_stream, OUT as write_out
        st = make_stream(model, f'{arm}_v{budget}', output_device='cuda')
        weights.append(fingerprint(write_out / f'b{budget}_maps.pt'))
    else:
        if arm not in ('base','last','off','lag2','edge','edge_shuffle'):
            raise ValueError(f'unknown arm {arm}')
        st = PrunedStream(model, output_device='cuda')
    model._stream = st
    return st, ctrl, weights


def cols_for(root):
    fields = ['index','dataset','scene','arm','budget','score_start','scored_frames','keys_scored',
              'ate','rpe_t','rpe_r','depth_abs_rel','point_nrmse']
    fields += [mode+'_'+metric for mode in ('commit','ordinary') for metric in ('ate','rpe_t','rpe_r')]
    rows = []
    for p in sorted((root/'results').glob('*/*.json')):
        row = json.loads(p.read_text())
        if row['complete']:
            rows.append(row)
    output = io.StringIO()
    csvout = csv.DictWriter(output, fields, extrasaction='ignore')
    csvout.writeheader()
    csvout.writerows(rows)
    tmp = root/'metrics.tmp'
    tmp.write_text(output.getvalue())
    tmp.replace(root/'metrics.csv')
    from summary import publish
    publish(root)


def preflight():
    frozen = json.loads((ARCHIVE/'protocol.json').read_text())
    old = {r['index']:r for r in frozen['cases']}
    rows = records()
    manifest = []
    native = []
    for r in rows:
        idx = r['manifest_id']
        assert token_mode_rec(r) == old[idx]
        gt, geom = ground_truth(r)
        assert gt.shape == (r['score_frames'],4,4) and np.isfinite(gt).all()
        if geom is not None:
            assert len(geom)==r['score_frames']
        path = ARCHIVE/'runs'/f'{idx:02}'/'native_0.poses.npy'
        trajectory = np.load(path)
        expected = json.loads(path.with_name('native_0.json').read_text())
        m = pose_metrics(trajectory[r['score_at']:],gt)
        assert all(np.isclose(val,expected[key],rtol=0,atol=1e-11) for key,val in m.items())
        assert all(Path(im).exists() for im in r['images'])
        native.append(dict(index=idx,dataset=r['dataset'],scene=r['scene'],
                           **{k:v for k,v in expected.items() if k in ('ate','rpe_t','rpe_r','depth_abs_rel','point_nrmse')},
                           pose_sha256=fingerprint(path),image_sha256=old[idx]['images_sha256']))
        manifest.append(old[idx])
    save(OUT/'frozen_windows.json',{'cases':manifest,'native':native,'cuts':CUTS,
         'score_frames_total':sum(r['score_frames'] for r in rows),'source':str(ARCHIVE/'protocol.json'),
         'metrics':'Official Sim(3) ATE and adjacent RPE; one clip median depth scale on the same valid GT points. Quality only.'})
    return rows


@torch.inference_mode()
def run_scene(model, r, budget, arm):
    idx = r['manifest_id']
    dest = OUT/'results'/f'b{budget:02}_{arm}'/f'{idx:02}.json'
    if dest.exists():
        return
    gt, geom = ground_truth(r)
    frames = model.prepare(r['images'])[0].to('cuda')
    assert tuple(frames.shape)==(r['frames'],3,288,512)
    st, ctrl, weights = open_arm(model,arm,budget)
    key = keys(r)
    pos = r['score_at']
    poses = []
    points = []
    seen = 0
    try:
        for i, frame in enumerate(frames):
            persistent = i in key
            if ctrl is not None:
                ctrl.begin(persistent)
            try:
                pred = st.online(frame,persistent=persistent)
            except BaseException:
                if ctrl is not None:
                    ctrl.abort()
                raise
            if ctrl is not None:
                ctrl.finish()
            if pred is None:
                continue
            n = len(pred['poses_c2w'])
            poses.append(pred['poses_c2w'].cpu().numpy())
            assert 'depth' in pred and n == len(pred['depth'])
            if geom is not None:
                for j in range(n):
                    t = seen+j-pos
                    if t < 0:
                        continue
                    v,u,_ = geom[t]
                    z = pred['depth'][j].squeeze(-1)[v,u].float().cpu().numpy()
                    K = pred['intrinsics'][j].cpu().numpy()
                    points.append((np.stack((u,v,np.ones_like(u)),1) @ np.linalg.inv(K).T)*z[:,None])
            seen += n
        assert seen==r['frames'] and st.frame_count==len(key) and seen-pos==len(gt)
        traj = np.concatenate(poses)
        assert traj.shape==(seen,4,4) and np.isfinite(traj).all()
        metrics = pose_metrics(traj[pos:],gt)
        metrics.update(grouped_pose_metrics(traj[pos:],gt,np.asarray([i in key for i in range(pos,seen)]),metrics))
        if geom is not None:
            assert len(points)==len(gt)
            metrics.update(geometry_metrics(points,geom))
        assert all(np.isfinite(x) and x>=0 for x in metrics.values())
        dest.parent.mkdir(exist_ok=True,parents=True)
        atomic_npy(dest.with_suffix('.poses.npy'),traj)
        save(dest,dict(index=idx,scene=r['scene'],dataset=r['dataset'],arm=arm,budget=budget,
                       complete=True,base_maps=weights,score_start=r['score_start'],scored_frames=len(gt),
                       keys_scored=sum(i>=pos for i in key),cuts=CUTS[budget],**metrics))
        cols_for(OUT)
        print('saved',dest,metrics,flush=True)
    finally:
        st.close()
        del frames
        gc.collect()
        torch.cuda.empty_cache()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--preflight',action='store_true')
    ap.add_argument('--arms',nargs='+',default=['base'])
    ap.add_argument('--budgets',type=int,nargs='+',default=[12,16])
    ap.add_argument('--cases',type=int,nargs='+',default=[10,3,11,6,4,0])
    args=ap.parse_args()
    rows={r['manifest_id']:r for r in preflight()}
    if args.preflight:
        print('Verified per-window native poses, ground truth, key table, image hash and inputs; 1094 scored frames.')
        return
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    path=ROOT/'weight/lingbot-map-v2-base-streaming'
    model=load_model(path/'model_weights.pt',config=path/'config.json',compile=True,depth=True)
    assert model.config.sliding_window==64 and model.config.scale_frames==8
    for idx in args.cases:
        for budget in args.budgets:
            for arm in args.arms:
                print('run',idx,budget,arm,flush=True)
                run_scene(model,rows[idx],budget,arm)


if __name__=='__main__':
    main()
