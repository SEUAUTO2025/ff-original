"""Freeze a calibrated candidate on paired development clips before wider testing."""
import json
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import os

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/lingbot_spatial_recompute'
SCORER='/root/miniconda3/envs/abot-lite/bin/python'
BASE='differential.temporal_first_512'
NATIVE='fast_region.native'
PEERS={'rollout_correct.rollout32_all_512':'rollout_correct.conditional32_all_512',
       'rollout_correct.rollout32_patch_512':'rollout_correct.conditional32_patch_512',
       'geometry_correct.pose32_all_512':'geometry_correct.shuffle32_all_512'}

def score():
    subprocess.run([SCORER,str(HERE/'score_runs.py')],cwd=ROOT,check=True)

def main():
    score()
    base=OUT/'runs/dev_128_r1'
    select=OUT/'rollout_selection.json'
    if select.exists():
        data=json.loads(select.read_text())
    else:
        records=[]
        def read(name,scene):
            return json.loads((base/name/scene/'spatial_quality.json').read_text())
        for name in PEERS:
            cases=[]
            for scene in ['kitti/09','7scenes/office']:
                r=read(name,scene); b=read(BASE,scene)
                if r['start']!=b['start'] or r['frames']!=b['frames']:raise ValueError('Unpaired scenes')
                cases.append(dict(scene=scene,fps=r['fps'],single_fps=b['fps'],ate=r['ate_m']/b['ate_m'],rpe=r['rpe_rotation_deg']/b['rpe_rotation_deg'],
                                 f1_delta=r['f1_5cm_pct']-b['f1_5cm_pct'] if 'f1_5cm_pct' in r else None))
            speed=sum(1/x['single_fps'] for x in cases)/sum(1/x['fps'] for x in cases)
            eligible=speed>=1.04 and all(c['ate']<=1.10 and c['rpe']<=1.25 and (c['f1_delta'] is None or c['f1_delta']>=-1.) for c in cases)
            records.append(dict(policy=name,cases=cases,speed_vs_single=speed,eligible=eligible,mean_rpe=sum(c['rpe'] for c in cases)/len(cases)))
        ok=sorted((r for r in records if r['eligible']),key=lambda r:r['mean_rpe'])
        chosen=ok[0]['policy'] if ok else None
        data=dict(created=datetime.now(timezone.utc).isoformat(),reference=BASE,development=records,selected=chosen,
                  criteria='Compared to single-stage. Pooled FPS >=1.04x, each ATE <=1.10x and rotation RPE <=1.25x, indoor F1 loss <=1 point. Limits are exploratory and only prioritize independent runs.')
        tmp=select.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(select)
    win=data['selected']
    if win:
        for suite,length,repeat in [('transfer',192,1),('test',256,1),('dev',128,2)]:
            for policy in [win,PEERS[win],BASE,NATIVE]:
                subprocess.run(['bash',str(HERE/'run_cases.sh'),policy,'--suite',suite,'--frames',str(length),'--repeat',str(repeat)],cwd=ROOT,check=True,env={**os.environ,'LINGBOT_PRIORITY_JOB':'1'})
            score()
    print(json.dumps(data),flush=True)
if __name__=='__main__':
    main()
