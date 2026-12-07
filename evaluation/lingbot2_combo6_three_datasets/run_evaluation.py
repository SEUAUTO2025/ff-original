"""Resumable paired evaluation against the original LingBot v2 sequence outputs."""
import csv
import fcntl
import json
import subprocess
import sys
import traceback
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/'lingbot2_vs_abot_20261130'
sys.path.insert(0, str(BASE))
from score import dump, score


def read(p):
    return json.loads(p.read_text())


def sequence_rows(record, dest):
    dataset, scene, n = record['dataset'], record['scene'], record['frames']
    rows = []
    for variant, folder in [('original', BASE/'results'/dataset/scene/'lingbot2'), ('combo6', dest)]:
        inference = read(folder/'inference.json')
        assert inference['frame_list_sha256'] == record['frame_list_sha256'] and inference['frames'] == n
        native = inference['native']
        if variant == 'original':
            ref = native
        else:
            assert native['persistent_raw_ids'] == ref['persistent_raw_ids']
            assert native['checkpoint_sha256'] == ref['checkpoint_sha256']
            assert 'training_free_variant' in native
        metrics = read(folder/'metrics.json')
        eff = read(folder/'efficiency.json')
        times = np.load(folder/'forward_seconds.npy')
        assert len(times) == n and np.all(np.isfinite(times)) and np.all(times>0)
        row = dict(dataset=dataset,scene=scene,variant=variant,frames=n,**metrics['pose'],
                   fps=float(n/times.sum()),peak_allocated_gib=eff['peak_allocated_gib'])
        if dataset == '7scenes':
            dense = metrics['dense']
            assert dense['sampled_frames'] == len(range(0,n,5))
            row.update(dense['geometry_sim3_icp'])
        rows.append(row)
    return rows


def write_tables(rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    path = HERE/'per_sequence.csv'
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
    grouped = []
    for ds in ('kitti','vbr','7scenes'):
        for variant in ('original','combo6'):
            group = [r for r in rows if r['dataset']==ds and r['variant']==variant]
            if group:
                grouped.append(dict(dataset=ds,variant=variant,scored_sequences=len(group),
                    **{k:float(np.mean([r[k] for r in group])) for k in group[0]
                       if k not in ('dataset','scene','variant','frames')}))
    dump(HERE/'dataset_means.json',grouped)


def main():
    lock = (HERE/'.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    recs = read(BASE/'manifest.json')
    # Score a short outdoor sequence first, then the seven indoor clouds.
    recs.sort(key=lambda r: (0 if (r['dataset'],r['scene'])==('kitti','04') else
                              {'7scenes':1,'kitti':2,'vbr':3}[r['dataset']],r['frames']))
    rows, failures = [], []
    def status(state, **current):
        dump(HERE/'status.json',dict(state=state,scored=len(rows)//2,total=len(recs),failures=failures,**current))
    for r in recs:
        ds, scene = r['dataset'],r['scene']
        dest = HERE/'results'/ds/scene
        dest.mkdir(parents=True,exist_ok=True)
        manifest = BASE/'data'/ds/scene/'manifest.json'
        try:
            if not (dest/'inference.json').exists():
                status('inference',dataset=ds,scene=scene,frames=r['frames'])
                with (dest/'worker.log').open('a') as log:
                    subprocess.run(['bash',str(BASE/'run_worker.sh'),'lingbot2_combo6','--manifest',
                                    str(manifest),'--output',str(dest)],check=True,stdout=log,stderr=subprocess.STDOUT)
            if not (dest/'metrics.json').exists():
                status('scoring',dataset=ds,scene=scene)
                score(manifest,dest)
            rows.extend(sequence_rows(r,dest))
            write_tables(rows)
        except Exception as exc:
            traceback.print_exc()
            failures.append(dict(dataset=ds,scene=scene,error=str(exc)))
    status('complete' if not failures else 'incomplete')
    if failures:
        sys.exit(1)


if __name__=='__main__':
    main()
