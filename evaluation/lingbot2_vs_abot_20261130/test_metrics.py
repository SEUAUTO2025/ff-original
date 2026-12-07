import csv
import json
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from score import sim3, transform, pose_score, cloud_metrics, icp, HERE


class MetricsChecks(unittest.TestCase):
    def test_sim3_known_transform(self):
        x=np.random.default_rng(7).normal(size=(200,3))
        R=Rotation.from_rotvec([.2,-.3,.4]).as_matrix()
        y=transform(x,2.5,R,np.array([1.,2.,3.]))
        np.testing.assert_allclose(transform(x,*sim3(x,y)),y,atol=1e-12)

    def test_pose_sim3_and_rpe(self):
        p=np.tile(np.eye(4),(200,1,1));p[:,:3,3]=np.random.default_rng(2).normal(size=(200,3)).cumsum(0)
        r=Rotation.from_rotvec([.1,.2,.3]).as_matrix();g=p.copy()
        g[:,:3,3]=transform(p[:,:3,3],3,r,np.array([4,5,6]));g[:,:3,:3]=r@p[:,:3,:3]
        metrics=pose_score(p,g)[0]
        self.assertTrue(all(v<1e-10 for v in metrics.values()),metrics)

    def test_dense_identity(self):
        p=np.random.default_rng(2).normal(size=(1000,3))
        out=cloud_metrics(p,p)
        self.assertEqual(out['cd_m'],0)
        self.assertEqual(out['f1_05_percent'],100)
        corrected,_,_=icp(p+.005,p)
        self.assertLess(cloud_metrics(corrected,p)['cd_m'],1e-10)

    def test_historical_abot_all_18_trajectories(self):
        records=json.loads((HERE/'manifest.json').read_text())
        for dataset in ['kitti','vbr']:
            old=HERE.parents[1]/f'outputs/unified_{dataset}/abot_recon/{dataset}-long/seq_metrics.csv'
            with old.open() as f: rows=list(csv.DictReader(f))
            for m in [r for r in records if r['dataset']==dataset]:
                expected=next(r for r in rows if (f'{int(r["seq"]):02}' if dataset=='kitti' else r['seq'])==m['scene'])
                actual=pose_score(np.load(m['abot_reused_poses']),np.load(m['gt']))[0]
                for a,b in [('ate_m','ATE'),('rpe_translation_m','RPE trans'),('rpe_rotation_deg','RPE rot')]:
                    self.assertAlmostEqual(actual[a],float(expected[b]),delta=max(1e-6,abs(float(expected[b]))*1e-5),msg=(dataset,m['scene'],a))


if __name__=='__main__': unittest.main(verbosity=2)
