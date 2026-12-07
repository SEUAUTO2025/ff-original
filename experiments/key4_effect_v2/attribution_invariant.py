"""Compare raw fixed and learned v1 c2w poses at shared native calls and history writes."""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/key4_effect_v2/attribution'
sys.path.insert(0, str(ROOT / 'experiments/key4_refresh_value'))
from metrics import _alignment

def uniform_selection():
    p = ROOT / 'baseline/lingbot-map-v2/lingbot_map2/utils/load_fn.py'
    spec = importlib.util.spec_from_file_location('lingbot_selection', p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.uniform_keyframe_ids

def rms(values):
    return float(np.sqrt(np.mean(values**2)))

def inspect(route, select):
    m = json.loads((route / 'manifest.score.json').read_text())
    source = json.loads((route / 'fixed/inference.json').read_text())['source_frames']
    gt = np.load(m['gt'])
    pred = [np.load(route / method / 'poses_raw.npy') for method in ('fixed','fast')]
    n = len(gt)
    assert all(p.shape==gt.shape and p.dtype==pred[0].dtype for p in pred)
    valid = np.isfinite(gt).all(axis=(1,2))
    assert valid.all()
    ids = np.arange(n)
    write = np.isin(ids, select(source, prefix=8))
    with np.load(route/'fixed/timing_and_route.npz') as f,np.load(route/'fast/timing_and_route.npz') as g:
        a,b=f['actions'],g['actions']
    assert np.all(a[write]=='native') and np.all(b[write]=='native')
    same_native = (a=='native')&(b=='native')
    all_full = (a!='match')&(b!='match')
    # Match pose_score's Sim(3), fitted to the complete fixed sequence, then reused for v1.
    s,R,t = _alignment(pred[0],gt)
    centers = [s*p[:,:3,3].astype(np.float64)@R.T+t for p in pred]
    gt_dist = [np.linalg.norm(c-gt[:,:3,3], axis=1) for c in centers]
    official = json.loads((route/'fixed/metrics.json').read_text())['pose']['ate_m']
    np.testing.assert_allclose(rms(gt_dist[0]),official,rtol=2e-7)
    mutual_dist = np.linalg.norm(centers[0]-centers[1], axis=1)
    element_delta = np.max(np.abs(pred[0]-pred[1]),axis=(1,2))
    bits0,bits1=(np.ascontiguousarray(p).view(np.uint8).reshape(n,-1) for p in pred)
    bitwise_equal=np.all(bits0==bits1,axis=1)
    groups = {
        'all': np.ones(n,bool),
        'init_first8':ids<8,
        'writes':write,
        'writes_after_first8':write&(ids>=8),
        'between_writes':~write,
        'both_native_planned':same_native,
        'both_native_planned_nonwrite':same_native&~write,
        'both_full_including_fallback':all_full,
        'any_match':~all_full,
    }
    rows=[]
    for key,mask in groups.items():
        if not mask.any(): continue
        rows.append(dict(dataset=m['dataset'],scene=m['scene'],split=key,n=int(mask.sum()),
                         bitwise_equal_poses=int(bitwise_equal[mask].sum()),
                         max_abs_4x4=float(element_delta[mask].max()),
                         max_pose_center_delta_m=float(mutual_dist[mask].max()),
                         rms_pose_center_delta_m=rms(mutual_dist[mask]),
                         fixed_gt_rmse_m=rms(gt_dist[0][mask]),v1_gt_rmse_m=rms(gt_dist[1][mask])))
    return rows

def main():
    select=uniform_selection()
    long=ROOT/'outputs/key4_effect_v2/long'
    out=[]
    for name in ['kitti/03','7scenes/office','vbr/colosseo_train0_processed_aligned']:
        out.extend(inspect(long/name,select))
    with (OUT/'write_pose_invariant.csv').open('w') as f:
        writer=csv.DictWriter(f,out[0]);writer.writeheader();writer.writerows(out)
    md=['# Pose agreement at compulsory writes','',
        'Compare fixed Key4 and frozen v1 on the same 512-input stream and Uniform320 write IDs. Bitwise equality is checked on all 16 saved float32 elements of each raw camera-to-world matrix before alignment. For GT errors, one Sim(3) is fitted to fixed Key4 and GT on the entire evaluated trajectory and applied to both methods. Reported fixed all-frame RMSE was checked against the official scorer. Colosseo uses 768 frames of an 8,815-frame sequence, with the original full-length write schedule.','',
        '| Scene | Frames compared | Count | Bitwise equal | Largest raw matrix difference | Fixed GT RMSE (m) | v1 GT RMSE (m) |','|---|---|---:|---:|---:|---:|---:|']
    for r in out:
        if r['split'] in ('writes','between_writes','both_native_planned_nonwrite','both_full_including_fallback','all'):
            md.append('| {scene} | {split} | {n} | {bitwise_equal_poses} | {max_abs_4x4:.6g} | {fixed_gt_rmse_m:.5f} | {v1_gt_rmse_m:.5f} |'.format(**r))
    md+=['','The first eight initialization poses are included in writes; separate counts are in the CSV. Native includes all successful scheduled full forwards; the separate inclusive-full group also includes full forward following a failed match. Comparisons cover saved poses for these routing variants. Model KV tensors were not dumped.']
    (OUT/'write_pose_invariant.md').write_text('\n'.join(md)+'\n')
    print('\n'.join(md[6:-2]))

if __name__=='__main__':
    main()
