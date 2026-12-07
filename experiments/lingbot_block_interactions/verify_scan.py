"""Verify sparse scans against stored native-resolution outputs from the independent previous run."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/lingbot_block_interactions'
ARCH=ROOT/'outputs/lingbot_block_geometry/runs/clips'
def check():
    sample=json.loads((OUT/'sampling.json').read_text())['scenes']
    records=[]
    for scene,spec in sample.items():
        base=OUT/'runs/single'/scene
        if not (base/'b48.npz').is_file(): continue
        ids=np.asarray(spec['sample_ids'])
        idx=ids-spec['start']
        for arm in ('b09','b10','b23','b24','b37','b38'):
            with np.load(base/(arm+'.npz')) as cur, np.load(ARCH/arm/scene/'depth_samples.npz') as old:
                assert np.array_equal(cur['ids'],ids)
                assert np.array_equal(cur['poses'],np.load(ARCH/arm/scene/'poses.npy')[idx]),(scene,arm,'pose')
                assert np.array_equal(cur['intrinsics'],old['intrinsics'][idx]),(scene,arm,'K')
                if 'depth' in cur:
                    assert np.array_equal(cur['depth'],old['depth'][idx]),(scene,arm,'depth')
                records.append(dict(scene=scene,arm=arm,frames=len(ids),pose_exact=True,K_exact=True,
                                    depth_exact=True if 'depth' in cur else None))
        with np.load(OUT/'native_trace'/scene/'energy.npz') as z:
            assert z['energy'].shape==(len(ids),48,576) and np.array_equal(z['ids'],ids)
            assert np.isfinite(z['energy']).all()
    tmp=OUT/'archive_verification.tmp';tmp.write_text(json.dumps(records,indent=2));tmp.replace(OUT/'archive_verification.json')
    print('independently verified',len(records),'clip arms',sum(r['frames'] for r in records),'poses/K',
          sum(r['frames'] for r in records if r['depth_exact']),'depth grids')
if __name__=='__main__':check()
