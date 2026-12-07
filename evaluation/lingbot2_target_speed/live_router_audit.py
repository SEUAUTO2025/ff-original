"""Compare real masks and predictions with the same frozen calibration and the bare backbone."""
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/lingbot2_neural_regions'
RAW=ROOT/'outputs/lingbot2_target_speed'


def main():
    source=json.loads((OUT/'map_gain_ridge_results.json').read_text())
    rooms=source.get('scenes',source.get('results',source))
    rows=[]
    for scene,split in [('fire','region_new'),('pumpkin','region_new'),('chess','region_last'),('heads','region_last')]:
        if scene not in rooms:continue
        ref=RAW/split/'fast_region.uniform_384'/'7scenes'/scene
        for policy,fitted in [('map_readout.map_5','full_map'),('map_readout.depth_5','full_depth'),
                              ('map_readout.position_5','xy_map'),('map_readout.sensor_5','full_map'),
                              ('map_readout.scalar_5','full_map'),('map_readout.sensorposition_5','xy_map'),
                              ('map_readout.compiledsensor_5','full_map')]:
            folder=RAW/split/policy/'7scenes'/scene
            if not (folder/'meta.json').exists():continue
            data=rooms[scene]
            poses=np.load(folder/'poses.npy')
            poses0=np.load(ref/'poses.npy')
            with np.load(folder/'depth_samples.npz') as z,np.load(ref/'depth_samples.npz') as base:
                np.testing.assert_array_equal(z['ids'],base['ids'])
                ordinary=np.isin(z['ids'],data['ordinary_ids'])
                mask=z['routed_tiles'][ordinary]
                expected=np.array(data['budgets']['5']['models'][fitted]['chosen_tiles'])
                overlap=np.take_along_axis(mask,expected,axis=1).sum(axis=1)
                image_mask=z['routed_tiles'].reshape(-1,6,8).repeat(6,axis=1).repeat(8,axis=2)
                outside=np.count_nonzero(z['depth'][~image_mask]!=base['depth'][~image_mask])
                rows.append(dict(scene=scene,policy=policy,ordinary=int(ordinary.sum()),
                                 recovered_ids=int(overlap.sum()),expected=int(expected.size),
                                 exact_frames=int((overlap==5).sum()),outside_depth_samples_changed=int(outside),
                                 pose_exact=np.array_equal(poses,poses0),
                                 intrinsics_exact=np.array_equal(z['intrinsics'],base['intrinsics']),
                                 same_pass_coarse_exact=np.array_equal(z['same_pass_coarse'],base['depth'])))
    (OUT/'live_router_audit.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(rows)


if __name__=='__main__':
    main()
