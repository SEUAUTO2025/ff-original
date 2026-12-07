"""Measure how closely future genuine neural reads duplicate the matched-output native writer."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/write_value_round1/learned'

def report():
    rows=[]
    for seq in sorted((OUT/'test2').glob('*')):
        oracle=seq/'native_matched.npz'
        if not oracle.is_file():continue
        with np.load(oracle) as z:
            pose,depth,actions=z['poses'],z['depth'],z['actions']
        for policy in ['age4','skip','clock','project','project_repeat','motion','landmarks','pose','appearance','selected_landmarks','head_copy','head_learned']:
            file=seq/f'{policy}.npz'
            if not file.exists():continue
            with np.load(file) as z:
                p,d,a=z['poses'],z['depth'],z['actions']
            reads=np.flatnonzero(np.isin(actions,['write','refresh','failed_cheap_native','fallback']) & np.isin(a,['write','refresh','failed_cheap_native','fallback']) & (np.arange(len(a))>=32))
            delta=(np.linalg.inv(pose[reads])@p[reads]); native_depth=np.median(depth[reads],axis=(1,2))
            rows.append(dict(seq=seq.name,policy=policy,reads=reads.size,
                             depth_pct=np.mean(np.abs(d[reads]-depth[reads])/depth[reads])*100,
                             pose_translation_pct=np.mean(np.linalg.norm(delta[:,:3,3],axis=1)/native_depth)*100,
                             pose_rotation_deg=np.mean(Rotation.from_matrix(delta[:,:3,:3]).magnitude())*180/np.pi))
    if not rows:return
    (OUT/'future_reads.json').write_text(json.dumps(dict(protocol='Common fully neural query frames after frame 32; direct, unaligned (same initialization), per-read comparison to native state with identical matched-output policy. Depth AbsRel (%) and pose translation (percent of native per-frame median depth); rotation in degrees. Local differences also accumulate across past writes. Numbers average per scene over chronological query frames.',rows=rows),indent=2,default=lambda obj:obj.item()))
if __name__=='__main__': report()
