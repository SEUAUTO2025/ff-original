"""Freeze shared frame lists, extract seq-01 only, and audit reusable ABot poses."""
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

BASE = Path('/root/autodl-tmp')
HERE = Path(__file__).resolve().parent
SCENES = ['chess', 'fire', 'heads', 'office', 'pumpkin', 'redkitchen', 'stairs']
VBR = ['campus_train0', 'campus_train1', 'ciampino_train1', 'colosseo_train0',
       'diag_train0', 'pincio_train0', 'spagna_train0']


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def prepare():
    data = HERE / 'data'
    data.mkdir(exist_ok=True)
    records, audit = [], []
    for dataset, names in [('kitti', [f'{i:02}' for i in range(11)]),
                           ('vbr', [s + '_processed_aligned' for s in VBR]),
                           ('7scenes', SCENES)]:
        for name in names:
            if dataset == 'kitti':
                root = BASE / 'datasets/kitti_odometry/dataset'
                folder = root / 'sequences' / name / 'image_2'
                raw = np.loadtxt(root / 'poses' / (name + '.txt')).reshape(-1, 3, 4)
                gt = np.tile(np.eye(4), (len(raw), 1, 1)); gt[:, :3] = raw
                images = sorted(folder.glob('*.png'))
            elif dataset == 'vbr':
                root = BASE / 'datasets/vbr' / name
                raw = np.loadtxt(root / 'camera_pose.txt')
                gt = np.tile(np.eye(4), (len(raw), 1, 1))
                gt[:, :3, :3] = Rotation.from_quat(raw[:, 4:8]).as_matrix()
                gt[:, :3, 3] = raw[:, 1:4]
                images = sorted((root / 'rgb').glob('*.png'))
            else:
                # Use a dedicated destination: the user's disk transfer may still write datasets/.
                folder = data / '7scenes' / name / 'seq-01'
                marker = folder.parent / 'extraction_complete.json'
                if not marker.exists():
                    archive = BASE / 'datasets/7scenes_archives' / (name + '.zip')
                    folder.mkdir(parents=True, exist_ok=True)
                    print('Extracting', name, 'seq-01', flush=True)
                    with zipfile.ZipFile(archive) as outer, tempfile.TemporaryFile(dir=data) as f:
                        with outer.open(f'{name}/seq-01.zip') as source:
                            shutil.copyfileobj(source, f, 8 << 20)
                        f.seek(0)
                        with zipfile.ZipFile(f) as inner:
                            selected = [z for z in inner.infolist() if z.filename.endswith(
                                ('.color.png', '.depth.png', '.pose.txt'))]
                            for z in selected:
                                target = folder / Path(z.filename).name
                                with inner.open(z) as src, target.open('wb') as dst:
                                    shutil.copyfileobj(src, dst)
                    write(marker, {'archive': str(archive), 'selected_files': len(selected)})
                images = sorted(folder.glob('*.color.png'))
                gt = np.stack([np.loadtxt(p.with_name(p.name.replace('.color.png', '.pose.txt')))
                               for p in images])
                assert len(images) == (500 if name == 'stairs' else 1000), (name, len(images))
                for p in images:
                    assert p.with_name(p.name.replace('.color.png', '.depth.png')).is_file()
            assert len(images) == len(gt) and len(images) >= 8, (dataset, name)
            assert np.isfinite(gt).all(), (dataset, name, 'GT nonfinite')
            assert all(p.stat().st_size > 0 for p in images), (dataset, name, 'empty RGB')
            scene_dir = data / dataset / name
            scene_dir.mkdir(parents=True, exist_ok=True)
            np.save(scene_dir / 'gt.npy', gt)
            paths = [str(p.resolve()) for p in images]
            digest = hashlib.sha256('\n'.join(paths).encode()).hexdigest()
            record = dict(dataset=dataset, scene=name, frames=len(images), images=paths,
                          gt=str(scene_dir / 'gt.npy'), frame_list_sha256=digest)
            if dataset != '7scenes':
                source = BASE / f'outputs/unified_{dataset}/abot_recon/{dataset}-long' / name
                try:
                    pred = np.load(source / 'pred_poses.npy', allow_pickle=False)
                    old_gt = np.loadtxt(source / 'gt_traj.txt')
                    assert pred.shape == gt.shape and np.isfinite(pred).all()
                    assert np.allclose(old_gt[:, 1:4], gt[:, :3, 3], atol=1e-6)
                    assert np.allclose(Rotation.from_quat(old_gt[:, [5,6,7,4]]).as_matrix(),
                                       gt[:, :3, :3], atol=1e-6)
                    # Old gt_traj uses wxyz, despite its .txt extension. Never parse it as TUM.
                    np.save(scene_dir / 'abot_reused_poses.npy', pred)
                    record['abot_reused_poses'] = str(scene_dir / 'abot_reused_poses.npy')
                    audit.append(dict(dataset=dataset, scene=name, decision='reuse_raw_poses_rescore',
                                      source=str(source / 'pred_poses.npy'), sha256=sha(source / 'pred_poses.npy'),
                                      gt_verified=True, frames=len(pred)))
                except (OSError, ValueError, AssertionError) as e:
                    audit.append(dict(dataset=dataset, scene=name, decision='rerun', reason=str(e)))
            write(scene_dir / 'manifest.json', record)
            records.append(record)
            print(dataset, name, len(images), 'reuse' if 'abot_reused_poses' in record else 'new', flush=True)
    write(HERE / 'manifest.json', records)
    write(HERE / 'reuse_audit.json', audit)
    weights = {'abot': BASE / 'ABot-Acceleration/weights/base/abot_recon.safetensors',
               'lingbot2': BASE / 'weight/lingbot-map-v2-base-streaming/model_weights.pt'}
    write(HERE / 'weights.json', {k: {'path':str(v), 'sha256':sha(v)} for k,v in weights.items()})
    print('Prepared', len(records), 'sequences;', sum(r['frames'] for r in records), 'frames', flush=True)


if __name__ == '__main__':
    prepare()
