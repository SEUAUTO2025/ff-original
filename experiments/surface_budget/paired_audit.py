"""Check equal inference budgets, state isolation and identical GT scoring schedules."""
import json
from pathlib import Path
import numpy as np
from score_common import OUT,load_gt,read


def run():
    results=[]
    for model in ['ling','abot']:
        for case in json.loads((OUT/'geometry/selection.json').read_text())['chosen']:
            scene,st=case['scene'],case['start']
            dr=OUT/model/f'{scene}_{st}'
            gt=load_gt(scene,st)
            d={p.stem:read(p) for p in dr.glob('*.npz') if p.stem in ['matching','quarter_guided','quarter_border','quarter_memory','quarter_border_memory','key4']}
            if len(d)!=6:raise ValueError(f'{model} {scene}: incomplete')
            def active(a):return a['roi'].reshape(len(a['ids']),-1).any(1)
            for m,a in d.items():
                np.testing.assert_array_equal(a['ids'],gt['ids'])
                np.testing.assert_array_equal(a['key'],gt['key'])
                if m!='key4':
                    np.testing.assert_array_equal(a['tracked'],d['matching']['tracked'])
                    np.testing.assert_array_equal(a['pose'],d['matching']['pose'])
            np.testing.assert_array_equal(active(d['quarter_guided']),active(d['quarter_border']))
            result=dict(model=model,scene=scene,nominal_common_keys=int(gt['key'].sum()),quarter_crops=int(active(d['quarter_guided']).sum()))
            for m,c in [('quarter_memory','quarter_guided'),('quarter_border_memory','quarter_border')]:
                a,b=d[m],d[c];memory=a['memory'].astype(bool)
                np.testing.assert_array_equal(a['roi'],b['roi']);np.testing.assert_array_equal(a['repair'],b['repair'])
                np.testing.assert_array_equal(a['z'][~memory],b['z'][~memory]);np.testing.assert_array_equal(a['conf'][~memory],b['conf'][~memory])
                assert not (memory & (b['conf']>0)).any() and not memory[~a['tracked']].any()
                result[m+'_extra_samples']=int(memory.sum())
            a=d['key4'];expected=(gt['ids']-st-7)%4==0
            np.testing.assert_array_equal(a['native_key'],expected)
            assert not active(a).any() and not a['tracked'][expected].any()
            result.update(key4_scheduled=int(expected.sum()),key4_total_full=int((~a['tracked']).sum()))
            results.append(result)
    (OUT/'paired_checks.json').write_text(json.dumps(results,indent=2))
    print('Verified',len(results),'backbone/clip pairs.')

if __name__=='__main__':run()
