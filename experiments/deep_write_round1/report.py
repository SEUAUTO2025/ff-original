from pathlib import Path
import json,csv,importlib.util
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/write_value_round1/deep_write';p=ROOT/'experiments/motion_writer_round1/score.py';spec=importlib.util.spec_from_file_location('deep_motion_common_score',p);common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common);common.DEST=OUT

def future_read(folder):
    o=folder/'native_matched.npz';o=o if o.exists() else OUT/'holdout'/folder.name/'native_matched.npz'
    with np.load(o) as z:po,dd,ac=z['poses'],z['depth'],z['actions']
    rows=[];good=('write','refresh','fallback','failed_cheap_native')
    for file in folder.glob('*.npz'):
        with np.load(file) as z:p,d,a=z['poses'],z['depth'],z['actions']
        mask=np.isin(a,good)&np.isin(ac,good)&(np.arange(len(a))>=32);q=po[mask];D=dd[mask];rel=np.linalg.solve(q,p[mask]);trans=100*np.mean(np.linalg.norm(rel[:,:3,3],axis=1)/np.median(D,axis=(1,2)));rot=np.mean(Rotation.from_matrix(rel[:,:3,:3]).magnitude())*180/np.pi;depth=np.mean(np.abs(d[mask]/D-1))*100
        rows.append(dict(split=folder.parent.name,seq=folder.name,policy=file.stem,n_common_reads=int(mask.sum()),depth_pct=float(depth),pose_translation_pct=float(trans),pose_rotation_deg=float(rot),composite=float(depth+trans+4*rot)))
    return rows

def main():
    future=[]
    for split in ('development','holdout','repeat'):
        for folder in sorted((OUT/split).glob('*')):
            if folder.name.startswith('7scenes-'):
                cloud=folder/'cloud.json';expected={p.stem for p in folder.glob('*.npz') if p.with_suffix('.json').exists()}
                if not cloud.exists() or set(json.loads(cloud.read_text())['scores'])!=expected:common.score_scene(folder)
            future+=future_read(folder)
    common.tables()
    with (OUT/'future_read.csv').open('w') as f:
        wr=csv.DictWriter(f,list(future[0]));wr.writeheader();wr.writerows(future)
    fm={(r['split'],r['seq'],r['policy']):r for r in future};rows=list(csv.DictReader((OUT/'metrics.csv').open()));frozen=json.loads((OUT/'frozen.json').read_text());lines=['# Deep-prefix evidence from current RGB','','A full donor records the true pre-pair-16 entrance. Cheap writes transport the donor entrance using causal geometry and correct it from target encoder innovation, then execute native pairs 16–23 to populate deep spatial evidence. Shallow and middle spatial pages are invisible. Camera and special status, emitted matching outputs and model resolution are controlled. Calibration chose its ridge penalty and shrinkage using six disjoint whole sequences.',f"Relative late-entrance MSE in cross-sequence calibration (copy=1): diagonal {frozen['diag']['mean']:.3f}, full ridge {frozen['ridge']['mean']:.3f}.",'','Both RPE components use adjacent frames. The future-read columns compare common fully neural readouts to the unchanged matched-output native history (same initialization, no per-method alignment).','', '| Split | Sequence | Method | FPS | ×Age4 | ATE (m) | Translation RPE (m) | Rotation RPE (deg) | Future depth delta (%) | Future translation (% depth) | Future rotation (deg) | Indoor F1@5cm |','|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        fr=fm[r['split'],r['seq'].replace('/','-'),r['policy']];v=lambda k,n: f'{float(r[k]):.{n}f}' if r[k] else '—';lines.append('| '+' | '.join([r['split'],r['seq'],r['policy'],v('fps',2),v('speedup',3),v('ate_m',4),v('rpe_m',4),v('rpe_deg',4),f"{fr['depth_pct']:.3f}",f"{fr['pose_translation_pct']:.3f}",f"{fr['pose_rotation_deg']:.3f}",v('f1_5cm',2)])+' |')
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    main()
    from panel import main as panel
    panel()
    from verification import main as verify_repeated
    verify_repeated()
