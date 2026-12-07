"""Compare canonical forward predictions to previously saved native outputs on identical initial histories."""
import json
import numpy as np
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/lingbot_block_geometry'
OLD=ROOT/'outputs/lingbot_pruning_guided/runs'
SCAN=[OLD,ROOT/'outputs/lingbot_speed_budget/cache_comparison/runs', ROOT/'outputs/lingbot2_target_speed']
def read(path):return json.loads((path/'meta.json').read_text())
def compare():
    archive=[p.parent for base in SCAN for p in base.glob('*/native/*/*/meta.json')]
    rows=[]
    for p in sorted((OUT/'runs/clips/native').glob('*/*/meta.json')):
        folder=p.parent;m=read(folder)
        sel=next((q for q in archive if (q.parent.name,q.name)==(folder.parent.name,folder.name)
                  and read(q)['warmup_start']==m['warmup_start'] and
                  read(q)['raw_ids'][:len(m['raw_ids'])]==m['raw_ids']),None)
        if sel is None:continue
        pose=np.load(folder/'poses.npy');oldpose=np.load(sel/'poses.npy')[:len(pose)]
        row=dict(scene=m['sequence'],old_path=str(sel),poses_equal=bool(np.array_equal(pose,oldpose)),
                 num_pose=len(pose),max_pose_element_delta=float(np.abs(pose-oldpose).max()))
        if (sel/'depth_samples.npz').exists():
            with np.load(folder/'depth_samples.npz') as d,np.load(sel/'depth_samples.npz') as e:
                common,i,j=np.intersect1d(d['ids'],e['ids'],return_indices=True)
                row.update(num_depth=len(common),depth_equal=bool(np.array_equal(d['depth'][i],e['depth'][j])),
                    intrinsics_equal=bool(np.array_equal(d['intrinsics'][i],e['intrinsics'][j])))
        rows.append(row)
    (OUT/'archived_native_checks.json').write_text(json.dumps(rows,indent=2))
    print('archived canonical comparisons:',[(r['scene'],r['poses_equal'],r.get('depth_equal')) for r in rows])
if __name__=='__main__':compare()
