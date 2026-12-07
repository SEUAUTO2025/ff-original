"""Render the learned writer results without dependence on GPU libraries."""
from pathlib import Path
import csv,json
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/write_value_round1/learned'

def render():
    frozen=json.loads((OUT/'frozen.json').read_text())
    lines=['# Geometry-conditioned camera memory write', '',
        'The input is a matched pose, donor depth scale, elapsed writes and optional coarse RGB change. Spatial memory and current matched outputs use the same projection control. Only the persistent special-token and camera-head states differ.',
        '', '## Cross-validation on entire calibration sequences','',
        '| Calibration sequence | Copy previous state | Motion extrapolation | Pose regression | Pose and RGB regression |',
        '| --- | ---: | ---: | ---: | ---: |']
    for i,s in enumerate(frozen['sequences']):
        lines.append(f"| {s} | 1.000 | {frozen['velocity'][i]:.3f} | {frozen['pose']['calibration_LoSO_relative_mse'][i]:.3f} | {frozen['appearance']['calibration_LoSO_relative_mse'][i]:.3f} |")
    lines+=['',f"Frozen model family: {frozen['chosen']}. The score is relative feature prediction MSE on canonical groups of internal states. The native teacher supplies targets only for fitting and scoring."]
    for split in ['test2','third4']:
        if not (OUT/split).exists(): continue
        lines+=['',f'## {split}','',
            '| Sequence | Policy | FPS | Relative to Age4 | ATE m | Rotation RPE ° | Depth deviation % vs Age4 | F1@5cm |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        for folder in sorted((OUT/split).iterdir()):
            cloud=folder/'cloud.json'
            gd=json.loads(cloud.read_text())['scores'] if cloud.exists() else {}
            b=folder/'age4.json'
            if not b.exists():continue
            ref=json.loads(b.read_text())
            for mode in ('age4','native_matched','skip','clock','project','project_repeat','motion','landmarks','pose','appearance','selected_landmarks','head_copy','head_learned'):
                p=folder/(mode+'.json')
                if not p.exists(): continue
                m=json.loads(p.read_text());f=gd.get(mode,{}).get('f1_05_percent')
                lines.append(f"| {m['seq']} | {mode} | {m['fps']:.2f} | {m['fps']/ref['fps']:.3f} | {m['ate_local_sim3_m']:.4f} | {m['rpe_rotation_deg']:.4f} | {m['depth_delta_pct']:.3f} | {f'{f:.2f}' if f is not None else '—'} |")
    lines+=['','Timing includes state capture, RGB/motion preprocessing, inference, approximate write publication and matching. Image decoding, resizing, uploading and output serialization are excluded. Each timing is one pass. Depth deviations use every sampled pixel (including filled estimates); indoor point clouds use registered ground truth at a common spatial and temporal sampling.']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    render()
