"""Summarize fixed-context oracle branches; explicitly separate teacher agreement and GT quality."""
import argparse
import csv
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / 'outputs/lingbot_spatial_recompute'


def write_rows(path, rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    if not fields:
        return
    with NamedTemporaryFile('w',dir=path.parent,encoding='utf8',delete=False,newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
        dest=Path(f.name)
    dest.replace(path)


def relative_rotations(poses):
    r=Rotation.from_matrix(poses[:,:3,:3])
    return r[:-1].inv()*r[1:]


def rms(values):
    return float(np.sqrt(np.mean(values**2))) if values.size else None


def random_peer_family(policy):
    if '@' not in policy:
        return None
    label, frac = policy.split('@',1)
    selector, dot, lift = label.partition('.')
    if re.fullmatch(r'p?random[0-9]+',selector):
        return None
    # Point selectors choose one sample within every disjoint cell. Block selectors
    # choose entire 2x2 tiles. Only randomize positions inside the same design.
    peer = 'prandom' if selector.startswith('p') else 'random'
    return re.compile(peer+r'[0-9]+'+re.escape(dot+lift+'@'+frac))


def compare_sequence(folder):
    ref=folder/'native'; meta=json.loads((ref/'meta.json').read_text())
    if meta['resolution'] != [512, 288]:
        raise ValueError(f'Input resolution differs from the native benchmark at {folder}')
    ids=np.asarray(meta['raw_ids']); committed=np.isin(ids, meta['commit_ids'])
    gt=json.loads(Path(meta['manifest']).read_text())['gt']
    truth=np.load(gt,mmap_mode='r')[ids]
    native=np.load(ref/'poses.npy')
    if np.all(committed):
        raise ValueError(f'No ordinary frames in {folder}')
    dd_truth,dd_native=map(relative_rotations,(truth,native))
    rows=[]
    for f in sorted(folder.glob('*/quality.json')):
        p=f.parent; m=json.loads((p/'meta.json').read_text()); policy=m['policy']
        for k in ('sequence','raw_ids','commit_ids','eager','warmup_start','resolution','schedule','manifest'):
            if m[k]!=meta[k]:
                raise ValueError(f'Unpaired {k} at {f}')
        quality=json.loads(f.read_text()); poses=np.load(p/'poses.npy')
        if not np.allclose(poses[committed],native[committed],atol=2e-5,rtol=1e-5):
            raise ValueError(f'Committed outputs differ from the native branch in {f}')
        angle_delta=lambda x,y:np.rad2deg((x.inv()*y).magnitude())
        rr=relative_rotations(poses)
        teacher_step=angle_delta(dd_native, rr)
        gt_step=angle_delta(dd_truth, rr)
        orientation=angle_delta(Rotation.from_matrix(native[:,:3,:3]), Rotation.from_matrix(poses[:,:3,:3]))
        row=dict(sequence=m['sequence'],start=int(ids[0]),frames=len(ids),schedule=m['schedule'],
                 policy=policy,clip_folder=str(folder),ordinary_frames=int((~committed).sum()),
                 teacher_ordinary_camera_orientation_RMS_deg=rms(orientation[~committed]),
                 teacher_adjacent_rpe_r_deg=rms(teacher_step),
                 teacher_ordinary_pair_rpe_r_deg=rms(teacher_step[~committed[1:]&~committed[:-1]]),
                 gt_ordinary_pair_rpe_r_deg=rms(gt_step[~committed[1:]&~committed[:-1]]),
                 gt_boundary_rpe_r_deg=rms(gt_step[committed[1:]^committed[:-1]]),
                 gt_ate_m=quality['pose']['ate_m'],gt_rpe_t_m=quality['pose']['rpe_translation_m'],
                 gt_rpe_r_deg=quality['pose']['rpe_rotation_deg'])
        depth=quality.get('depth')
        if depth is not None:
            row['gt_F1_5cm_percent']=depth['cloud_trajectory_sim3']['f1_05_percent']
            row['gt_absrel_valid']=depth['absrel_valid']
            if (p/'depth_samples.npz').exists() and (ref/'depth_samples.npz').exists():
                with np.load(p/'depth_samples.npz') as a, np.load(ref/'depth_samples.npz') as b:
                    if not np.array_equal(a['ids'],b['ids']):raise ValueError('Unpaired depth IDs')
                    keep=~np.isin(a['ids'],meta['commit_ids'])
                    z=a['depth'][keep].astype('float64');tz=b['depth'][keep].astype('float64')
                    if np.any(z<=0) or np.any(tz<=0) or not np.isfinite(z).all() or not np.isfinite(tz).all():
                        raise ValueError('Invalid student or teacher depth')
                    row['teacher_ordinary_logdepth_RMS']=rms(np.log(z)-np.log(tz))
        rows.append(row)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=DEFAULT)
    args=p.parse_args();rows=[]
    for f in sorted(args.root.rglob('native/meta.json')):
        if 'diagnostic' not in json.loads(f.read_text()):
            continue
        rows.extend(compare_sequence(f.parent.parent))
    out=args.root/'probe_analysis'
    out.mkdir(exist_ok=True)
    write_rows(out/'per_clip.csv',rows)
    keys=('gt_ate_m','gt_rpe_t_m','gt_rpe_r_deg','gt_F1_5cm_percent','teacher_ordinary_camera_orientation_RMS_deg','teacher_ordinary_logdepth_RMS')
    contrasted=[]
    for r in rows:
        peers=random_peer_family(r['policy'])
        if peers is None:continue
        seeds=[x for x in rows if x['clip_folder']==r['clip_folder'] and peers.fullmatch(x['policy'])]
        if not seeds:continue
        item={k:r[k] for k in ('sequence','start','frames','clip_folder','schedule','policy')}
        item['random_seeds']=','.join(x['policy'] for x in seeds)
        for k in keys:
            if k not in r:continue
            vals=np.array([x[k] for x in seeds],dtype='float64')
            item['delta_vs_random_mean_'+k]=r[k]-float(vals.mean());item['random_min_'+k]=float(vals.min());item['random_max_'+k]=float(vals.max())
        contrasted.append(item)
    write_rows(out/'paired_vs_random.csv',contrasted)
    print(f'{len(rows)} scored arms across {len({r["clip_folder"] for r in rows})} probe clips')
    print('Teacher diagnostics exclude committed frames where labeled. Seed min/max describes selector noise; it is not a confidence interval across clips.')


if __name__=='__main__':
    main()
