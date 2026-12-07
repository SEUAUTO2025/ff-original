"""Check fully enumerated candidate blocks against the actual two-block neural readout."""
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[2]/'outputs'
out=[]
for split,scene in [('paired1','office'),('heldout1','stairs'),('kitchen1','redkitchen'),('region_new','fire'),('region_new','pumpkin')]:
    def f(method):
        return root/'lingbot2_target_speed'/split/method/'7scenes'/scene/'depth_samples.npz'
    if not f('post_sweep.all_384').exists() or not f('post_neural.memory2_384').exists():
        continue
    with np.load(f('post_sweep.all_384')) as sweep,np.load(f('post_neural.memory2_384')) as pair:
        np.testing.assert_array_equal(sweep['ids'],pair['ids'])
        np.testing.assert_array_equal(sweep['same_pass_coarse'],pair['same_pass_coarse'])
        mask=pair['routed_tiles'].reshape(-1,6,8).repeat(6,axis=1).repeat(8,axis=2)
        actual=pair['depth'][mask].astype(float)
        error=np.abs(sweep['depth'][mask]-actual)/np.maximum(1e-8,actual)
        out.append(dict(scene=scene,pixels=len(error),max_relative=float(error.max()),
                        p99_relative=float(np.percentile(error,99)),fraction_exact=float((error==0).mean())))
(root/'lingbot2_neural_regions'/'sweep_agreement.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
