"""Run paired 512x288 clips with identical native key schedules and all output heads."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEGACY = ROOT / 'evaluation/lingbot2_target_speed'
sys.path.insert(0, str(LEGACY))
import torch
import bench
from lingbot_map2 import load_model

OUT = ROOT / 'outputs/lingbot_spatial_recompute'
OFFICIAL = ROOT / 'outputs/lingbot2_internal_compute/inputs'
CASES = {
    'dev': [('kitti/09',640), ('7scenes/office',256)],
    'transfer': [('kitti/02',1165),('7scenes/fire_seq-03',64),('vbr/diag_train0_processed_aligned',256)],
    'test': [('kitti/00',1135),('kitti/07',275),('7scenes/chess_seq-03',64),
             ('7scenes/redkitchen_seq-03',64),('vbr/colosseo_train0_processed_aligned',640)],
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('policy')
    parser.add_argument('--suite', choices=CASES, default='dev')
    parser.add_argument('--frames', type=int, default=128)
    parser.add_argument('--repeat', type=int, default=1)
    args = parser.parse_args()
    if args.policy != 'fast_region.native' and not args.policy.endswith('_512'):
        parser.error('This study uses only native 512x288 inputs')
    bench.OUT = OUT/'runs'
    bench.LENGTH = args.frames
    group=f'{args.suite}_{args.frames}_r{args.repeat}'
    for d in (HERE,LEGACY):
        for p in d.glob('*.py'):
            bench.LOADED_SOURCES[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    weights=ROOT/'weight/lingbot-map-v2-base-streaming'
    model=load_model(weights/'model_weights.pt',config=weights/'config.json',compile=True,depth=True)
    module,name=args.policy.split('.',1)
    importlib.import_module(module).install(model,name)
    with torch.inference_mode():
        paths=json.loads((bench.EVAL/'data/kitti/09/manifest.json').read_text())['images'][560:574]
        for _ in range(2):
            with model.create_stream(output_device='cuda') as stream:
                for i,path in enumerate(paths):
                    image=model.prepare(path).to('cuda')
                    if tuple(image.shape[-2:]) != (288,512):
                        raise ValueError('Non-native input shape')
                    stream.online(image,persistent=i<=8 or i==12)
        del stream
        for scene,start in CASES[args.suite]:
            manifest_root=OFFICIAL if '_seq-' in scene else bench.EVAL
            print(f'Running {args.policy} {scene} {start}:{start+args.frames} group={group}',flush=True)
            bench.run(model,args.policy,scene,start,group,manifest_root)

if __name__=='__main__':
    main()
