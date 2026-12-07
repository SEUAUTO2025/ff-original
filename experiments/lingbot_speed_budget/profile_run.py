"""Profile native and the existing single-stage temporal shortcut at equal resolution."""
from pathlib import Path
import gc
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'evaluation/lingbot2_target_speed'))
import torch
import bench
import differential
import fast_region
from lingbot_map2 import load_model
from lingbot_map2.utils.load_fn import uniform_keyframe_ids

OUT = ROOT/'outputs/lingbot_speed_budget/profile'
CASES = [('kitti/00', 1670, bench.EVAL), ('7scenes/chess_seq-03', 400, ROOT/'outputs/lingbot_pruning_guided/inputs')]
WARM, MEASURED = 64, 96


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    folder = ROOT/'weight/lingbot-map-v2-base-streaming'
    print('load model', flush=True)
    model = load_model(folder/'model_weights.pt', config=folder/'config.json', compile=True, depth=True)
    assert (model.width, model.height) == (512, 288)
    with torch.inference_mode():
        fast_region.install(model,'native')
        warm = json.loads((bench.EVAL/'data/kitti/09/manifest.json').read_text())['images'][560:574]
        with model.create_stream(output_device='cuda') as stream:
            for i,path in enumerate(warm):
                stream.online(model.prepare(path).to('cuda'),persistent=(i<=8 or i==12))
        del stream
        gc.collect()
        # Import the observers only after lazy compilation to keep startup costs separate.
        from profile_observers import measure, assemble
        for policy in ['native','current']:
            if policy == 'native':
                fast_region.install(model,'native')
            else:
                differential.install(model,'temporal_first_512')
            for scene,start,base in CASES:
                manifest = json.loads((base/'data'/scene/'manifest.json').read_text())
                keys = set(uniform_keyframe_ids(manifest['frames'],prefix=8))
                paths = manifest['images'][start-WARM:start+MEASURED]
                for profile in [False,True]:
                    tag = 'components' if profile else 'wall'
                    fname = OUT/(scene.replace('/','_')+'_'+policy+'_'+tag+'.json')
                    if fname.exists():
                        continue
                    print('begin',policy,scene,tag,flush=True)
                    rows = measure(model,paths,keys,start,WARM,profile)
                    saved = dict(policy=policy, scene=scene, start=start, warmup=WARM, measured=MEASURED, kind=tag, rows=rows)
                    fname.write_text(json.dumps(saved,indent=2))
                    print('end',policy,scene,tag,round(sum(row['wall_ms'] for row in rows)/len(rows),2),flush=True)
                    gc.collect()
        assemble(OUT)

if __name__=='__main__':
    main()
