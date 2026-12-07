"""Check that the order-reversed trials retain the same routing and geometric outputs."""
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/write_value_round1/deep_write'

def main():
    rows=[]
    for path in sorted((OUT/'repeat').glob('*/*.npz')):
        source=OUT/'holdout'/path.parent.name/path.name
        with np.load(source) as a,np.load(path) as b:
            rows.append(dict(seq=path.parent.name,policy=path.stem,actions_equal=bool(np.array_equal(a['actions'],b['actions'])),
                             max_pose_delta=float(np.abs(a['poses']-b['poses']).max()),
                             max_depth_delta=float(np.abs(a['depth']-b['depth']).max()),
                             fps_ratio=float(np.mean(a['sec'][32:])/np.mean(b['sec'][32:]))))
    (OUT/'repeat_check.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':
    main()
