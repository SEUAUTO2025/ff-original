"""Extend two official 7Scenes seq-03 prefixes in a new, self-contained manifest."""
import json
from io import BytesIO
from pathlib import Path
import shutil
from tempfile import TemporaryFile
from zipfile import ZipFile

from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PREVIOUS = ROOT / 'outputs/lingbot2_internal_compute/inputs/data/7scenes'
OUTPUT = ROOT / 'outputs/lingbot_pruning_guided/inputs/data/7scenes'
LIMIT = 656


def write_image(data, path, *, depth):
    with Image.open(BytesIO(data)) as im:
        im.load()
        pixels = np.asarray(im)
        if im.size != (640,480) or (depth and not (pixels.ndim == 2 and pixels.dtype.kind in 'ui' and pixels.dtype.itemsize >= 2)) or (not depth and im.mode != 'RGB'):
            raise ValueError(f'Unexpected image encoding at {path}')
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)


def prepare(room):
    scene = f'{room}_seq-03'
    base = json.loads((PREVIOUS/scene/'manifest.json').read_text())
    old_poses = np.load(base['gt'], allow_pickle=False)
    old_images = base['images']
    if len(old_images) != 320 or len(old_poses) != 320:
        raise ValueError('Expected exactly 320 original images and poses')
    for i, png in enumerate(old_images):
        f = Path(png)
        if not f.is_absolute() or f.name != f'frame-{i:06}.color.png' or not f.is_file() or not f.with_name(f'frame-{i:06}.depth.png').is_file():
            raise ValueError(f'Invalid original frame {f}')
    out = OUTPUT / scene
    out.mkdir(parents=True, exist_ok=True)
    with ZipFile(ROOT/f'datasets/7scenes_archives/{room}.zip') as outer:
        if outer.read(f'{room}/TestSplit.txt').decode().split() != base['official_test'] or 'sequence3' not in base['official_test']:
            raise ValueError('Expected official test sequence')
        with TemporaryFile(dir=out) as tmp, outer.open(f'{room}/seq-03.zip') as part:
            shutil.copyfileobj(part, tmp)
            with ZipFile(tmp) as inner:
                files = {Path(p).name: p for p in inner.namelist()}
                n = sum(k.endswith('.color.png') for k in files)
                if n != base['frames'] or n < LIMIT:
                    raise ValueError('Mismatch between archive and full sequence length')
                poses = []
                paths = []
                for i in range(LIMIT):
                    stem = f'frame-{i:06}'
                    raw_pose = inner.read(files[stem + '.pose.txt'])
                    pose = np.loadtxt(BytesIO(raw_pose))
                    if pose.shape != (4,4) or not np.isfinite(pose).all():
                        raise ValueError(f'Invalid pose at {scene} {i}')
                    poses.append(pose)
                    if i < len(old_images):
                        np.testing.assert_array_equal(pose, old_poses[i])
                        paths.append(old_images[i])
                    else:
                        for depth, suffix in [(False,'.color.png'),(True,'.depth.png')]:
                            path = out/(stem + suffix)
                            write_image(inner.read(files[path.name]), path, depth=depth)
                        (out/(stem + '.pose.txt')).write_bytes(raw_pose)
                        paths.append(str(out/(stem + '.color.png')))
    gt = out/'gt.npy'
    temp_gt = out/'gt.tmp.npy'
    np.save(temp_gt, np.stack(poses))
    np.testing.assert_array_equal(np.load(temp_gt)[:len(old_poses)], old_poses)
    temp_gt.replace(gt)
    manifest = {**base, 'images': paths,'gt':str(gt),'available_range':[0,LIMIT-1]}
    if manifest['images'][:320] != old_images:
        raise ValueError('Original frame paths changed')
    path = out/'manifest.json'
    tmp_manifest = out/'manifest.json.tmp'
    tmp_manifest.write_text(json.dumps(manifest)+'\n')
    tmp_manifest.replace(path)
    print(f'{scene}: {n} total; poses and image refs 0..{LIMIT-1}; 320 old poses exact; {2*(LIMIT-320)} added PNGs decoded', flush=True)


if __name__ == '__main__':
    for room in ['chess','redkitchen']:
        prepare(room)
