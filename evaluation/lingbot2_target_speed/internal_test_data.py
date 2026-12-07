"""Prepare the first 320 frames of four previously unused official 7Scenes test traversals."""
from io import BytesIO
import json
from pathlib import Path
import shutil
from tempfile import TemporaryFile
from zipfile import ZipFile

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'outputs/lingbot2_internal_compute/inputs'
ROOMS=['chess','fire','pumpkin','redkitchen']


def prepare():
    protocol={}
    for room in ROOMS:
        with ZipFile(ROOT/f'datasets/7scenes_archives/{room}.zip') as outer:
            keys=outer.read(f'{room}/TestSplit.txt').decode().split()
            key=next(int(k.removeprefix('sequence')) for k in keys if int(k.removeprefix('sequence'))!=1)
            seq=f'seq-{key:02d}'
            name=f'7scenes/{room}_{seq}'
            dest=BASE/'data'/name
            dest.mkdir(parents=True,exist_ok=True)
            protocol[name]=64
            if (dest/'manifest.json').exists():continue
            with TemporaryFile(dir=dest) as tmp,outer.open(f'{room}/{seq}.zip') as data:
                shutil.copyfileobj(data,tmp)
                with ZipFile(tmp) as inner:
                    files={Path(p).name:p for p in inner.namelist()}
                    n=sum(k.endswith('.color.png') for k in files)
                    poses=[];paths=[]
                    for i in range(320):
                        base=f'frame-{i:06}'
                        poses.append(np.loadtxt(BytesIO(inner.read(files[base+'.pose.txt']))))
                        for ext in ['.color.png','.depth.png']:
                            target=dest/(base+ext)
                            if not target.exists():target.write_bytes(inner.read(files[target.name]))
                        paths.append(str(dest/(base+'.color.png')))
            assert np.isfinite(poses).all() and n>=320
            np.save(dest/'gt.npy',poses)
            (dest/'manifest.json').write_text(json.dumps(dict(dataset='7scenes',scene=name.split('/')[1],frames=n,
                images=paths,gt=str(dest/'gt.npy'),available_range=[0,319],official_test=keys))+'\n')
    (BASE/'clips.json').write_text(json.dumps(protocol,indent=2)+'\n')


if __name__=='__main__':prepare()
