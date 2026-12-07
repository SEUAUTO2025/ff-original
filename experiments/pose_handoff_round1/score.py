"""Score native registered geometry at equal sampling, then report paired throughput and raw metrics."""
import csv,json,sys,numpy as np,importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
# The shared scorer imports a module also named score, so load under an unambiguous name.
spec=importlib.util.spec_from_file_location('common_rgbd',ROOT/'experiments/motion_writer_round1/score.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
def run(family):
    base=ROOT/'outputs/write_value_round1'/family
    folders=sorted([d.parent for d in base.glob('**/age4.json')])
    for d in folders:
        if '7scenes-' not in d.parent.name:continue
        if (d/'cloud.json').exists() and (d/'cloud.json').stat().st_mtime>=max(f.stat().st_mtime for f in d.glob('*.npz')):continue
        ref=d.parent/'r0';old=ref/'cloud.json'
        copied=False
        if d.name=='r1' and old.exists():
            C=json.loads(old.read_text());names=[f.stem for f in d.glob('*.npz')]
            same=True
            for name in names:
                with np.load(d/(name+'.npz')) as b,np.load(ref/(name+'.npz')) as a:
                    if not all(np.array_equal(a[k],b[k]) for k in ('poses','depth','K')):same=False;break
            if same:
                C['scores']={k:C['scores'][k] for k in names};C['parity']='exact equality of archived poses, sampled depth and intrinsics to first repetition'
                (d/'cloud.json').write_text(json.dumps(C,indent=2));copied=True
        if not copied:mod.score_scene(d)
    rows=[]
    for d in folders:
        dense=json.loads((d/'cloud.json').read_text())['scores'] if (d/'cloud.json').exists() else {}
        for path in d.glob('*.json'):
            if path.stem=='cloud':continue
            v=json.loads(path.read_text())
            if 'fps' not in v:continue
            g=dense.get(path.stem,{})
            rows.append(dict(seq=v['seq'],folder=str(d.relative_to(base)),rep=d.name,policy=path.stem,FPS=v['fps'],ATE=v['ate_local_sim3_m'],ATE_common=v['ate_common_m'],RPE_t=v['rpe_translation_m'],RPE_deg=v['rpe_rotation_deg'],F1_at5cm=g.get('f1_05_percent'),depth_GT=g.get('depth_absrel_gt_pct'),depth_teacher=v.get('depth_teacher_pct',v.get('depth_delta_pct')),cheap=v['counts'].get('cheap',0),bridge=v.get('accepted_bridge'),native_calls=sum(v['counts'].get(k,0) for k in ('write','refresh','failed_cheap','failed_cheap_native','fallback'))))
    if rows:
        with (base/'stream_metrics.csv').open('w') as f:
            w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    (base/'scoring_done').touch()
if __name__=='__main__':run(sys.argv[1])
