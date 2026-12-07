"""Replay only official keyframes, probe sparse output without updating persistent state."""
import json
from functools import partial
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'evaluation/lingbot2_commit_read'))
from probe import SpatialCache, Stream, load_model


def replay(model, sequence):
    base=ROOT/'outputs/lingbot2_commit_read'/sequence
    out=ROOT/'outputs/lingbot2_shadow_fix'/sequence
    out.mkdir(parents=True, exist_ok=True)
    manifest=json.loads((ROOT/'evaluation/lingbot2_vs_abot_20261130/data'/sequence/'manifest.json').read_text())
    info=json.loads((base/'A/inference.json').read_text())
    assert info['frame_list_sha256']==manifest['frame_list_sha256']
    ids=info['keyframes']
    reference=np.load(base/'A/poses_raw.npy')
    sparse=reference[ids].copy()
    stream=Stream(model,output_device='cuda')
    model._stream=stream
    for slot,index in enumerate(ids):
        frame=model.prepare(manifest['images'][index]).to('cuda')
        if stream.ready and stream._count>=24:
            stream._paged.sampled_read=True
            shadow=stream.online(frame,persistent=False)
            sparse[slot]=shadow['poses_c2w'].float().cpu().numpy().reshape(4,4)
        if stream.ready:
            stream._paged.sampled_read=False
        dense=stream.online(frame,persistent=True)
        if dense is not None:
            pose=dense['poses_c2w'].float().cpu().numpy().reshape(-1,4,4)
            np.testing.assert_array_equal(pose,reference[ids[slot-len(pose)+1:slot+1]])
        if slot%64==0:
            print(sequence,slot,len(ids),flush=True)
    stream.close()
    np.savez(out/'shadow.npz', ids=ids, sparse=sparse, dense=reference[ids])
    print('verified all dense poses',sequence,flush=True)


if __name__=='__main__':
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    weights=ROOT/'weight/lingbot-map-v2-base-streaming'
    model=load_model(weights/'model_weights.pt',config=weights/'config.json',compile=True,depth=True)
    m=json.loads((ROOT/'evaluation/lingbot2_vs_abot_20261130/data/kitti/09/manifest.json').read_text())
    model.warmup(m['images'][:10],output_device='cuda')
    model.local_layers=[]
    model.cache_factory=partial(SpatialCache,'sample',recent=16,tile=(2,2),retain_full_history=True)
    with torch.inference_mode():
        for sequence in ('kitti/09','7scenes/office'):
            replay(model,sequence)
