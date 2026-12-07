"""RGB-D validation plus scale and first-divergence diagnostics; consumes raw poses without writing the model."""
from pathlib import Path
import importlib.util,json,csv
import numpy as np
from report import OUT,ROOT,render
def run():
    spec=importlib.util.spec_from_file_location('transaction_shared_dense',ROOT/'experiments/motion_writer_round1/score.py')
    scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
    scorer.score_scene(OUT/'7scenes-office')
    rows=[]
    for folder in OUT.glob('*'):
        if not folder.is_dir() or not (folder/'age4.npz').exists():continue
        with np.load(folder/'age4.npz') as z:ref=z['poses'][:,:3,3].astype(float)
        B=ref-ref.mean(0)
        for f in folder.glob('*.npz'):
            with np.load(f) as z:P=z['poses'][:,:3,3].astype(float)
            A=P-P.mean(0);scale=np.sum(A*B)/np.sum(A*A)
            rms=float(np.sqrt(np.square(P-ref).sum(1).mean()))
            aligned=float(np.sqrt(np.square(scale*A-B).sum(1).mean()))
            rows.append(dict(seq=folder.name,policy=f.stem,scale_trajectory_to_ref=scale,raw_centre_delta=rms,after_scale_translation=aligned,remaining_fraction=aligned/rms if rms>1e-10 else 0.))
    with (OUT/'scale_diagnostic.csv').open('w') as fp:
        w=csv.DictWriter(fp,rows[0]);w.writeheader();w.writerows(rows)
    render()
    f=OUT/'report.md';cloud=json.loads((OUT/'7scenes-office/cloud.json').read_text())
    add=['','## Office RGB-D 诊断','','共 %d 张 RGB-D 真值帧与 %d 个有效采样点；每五帧采样，模型图每八像素，使用共同 Age4 尺度的深度和每个点云独立的几何 Sim(3)+ICP。' % (cloud['sampled_frames'],cloud['points']),'','| 方法 | F1@5cm (%) | F1@25cm (%) | GT 深度 AbsRel (%) |','|---|---:|---:|---:|']
    for k,v in cloud['scores'].items():add.append(f"| {k} | {v['f1_05_percent']:.3f} | {v['f1_25_percent']:.3f} | {v['depth_absrel_gt_pct']:.3f} |")
    add+=['','每个方法到同场景 Age4 轨迹的最小二乘标量与平移拟合结果在 scale_diagnostic.csv；拟合结果仅用于分辨尺度漂移。']
    f.write_text(f.read_text()+'\n'.join(add)+'\n')
if __name__=='__main__':run()
