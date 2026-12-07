from pathlib import Path
import csv,json,math
import numpy as np
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[2]
O=ROOT/'outputs/write_value_round1/adaptive_handoff'
KEYS=['nfull','ate_common_m','ate_local_sim3_m','rpe_translation_m','rpe_rotation_deg','depth']
HARD=['H','seed','frames','nfull','early','late','fallback','optional']

def load(p):
    with p.open() as f:data=list(csv.DictReader(f))
    for d in data:
        for k in HARD:d[k]=int(d[k])
        for k in KEYS[1:]:d[k]=float(d[k])
    return data

def group(sub):
    return sorted(set(d['scene'] for d in sub))

def mean(vals):
    return np.exp(np.log(np.stack(vals)).mean(0))

def vec(d):
    return np.array([d[k] for k in KEYS])

def compare(rows,H,arm,baseline,exact=False):
    sub=[d for d in rows if d['H']==H and d['mode']==arm]
    base=[d for d in rows if d['mode']==baseline and d['H']==(4 if baseline=='stock' else H)]
    scenes=defaultdict(list);valid=0;changed=0;draws=0;changing=set();samebudget=0
    for d in sub:
        bs=[r for r in base if r['clip']==d['clip']]
        if any(b['nfull']==d['nfull'] for b in bs):samebudget+=1
        if exact:bs=[b for b in bs if b['nfull']==d['nfull']]
        if not bs:continue
        draws+=len(bs)
        changed_now=any(b['mask']!=d['mask'] for b in bs)
        valid+=1;changed+=int(changed_now)
        if changed_now:changing.add(d['scene'])
        b=mean([vec(b) for b in bs]);scenes[d['scene']].append(vec(d)/b)
    paired={scene:mean(v) for scene,v in scenes.items()}
    ratios=mean(list(paired.values())).round(6) if paired else []
    return dict(H=H,arm=arm,baseline=baseline,exact=exact,clips=valid,scenes=len(paired),changed_clips=changed,changed_scenes=len(changing),matched_budget=samebudget,draws=draws,ratios=dict(zip(KEYS,ratios)),scene_ratios={s:dict(zip(KEYS,np.round(v,5))) for s,v in paired.items()})

def main():
    rows=load(O/'holdout.csv')
    summary=[]
    for H in [6,8]:
        for arm in ['age','clock','current','lag','previous','early','late']:
            for base,exact in [('stock',False),('clock',False),('clock',True),('random',True)]:
                summary.append(compare(rows,H,arm,base,exact))
        summary.extend([compare(rows,H,'current','lag'),compare(rows,H,'current','previous'),compare(rows,H,'current','age')])
    model=json.loads((O/'locked.json').read_text())['model']['current']
    def find(H,arm,base,exact=False):
        return next(d for d in summary if (d['H'],d['arm'],d['baseline'],d['exact'])==(H,arm,base,exact))
    out=['# Does geometric evidence locate a better time to pay for a new reference?','',
    'Six development windows from three scenes; fifteen held-out windows from nine other scenes. Each held-out scene has equal weight. A 0.5 geometric-to-native handoff and all mandatory Uniform320 writes are identical across scheduling arms. The stock Age4 baseline uses its original native handoff. The table reports ratios (lower is better); depth is dense disagreement with native depth, not ground-truth depth or cloud F1. Native calls are a cost surrogate; FPS has not been measured.','',
    'For each interval between known mandatory writes, we reserve one discretionary forward for each nominal period of 6 or 8. A centered clock spaces reservations evenly. Each reservation can move at most two frames in either direction. The gate predicts the near-future cost difference between refreshing now and waiting one more frame. Its inputs are current matching coverage and motion relative to the last genuine anchor. Every eligible estimate uses one matching attempt already required by the shared handoff; the model never sees an unpaid native result or any future input. All required matching failures still cause a full forward. A clip boundary truncates the online schedule.','',
    f'Offline counterfactual labels are differences in five-step rotation/translation RPE plus native-depth disagreement under the two possible refresh times. {model["n"]} valid labels existed across the six calibration windows ({model["counts"]}). Stairs had no two consecutive optional frames because of its mandatory-write stride of two. A native refresh at a failure can push two policies to different realized costs. Equal-cost random results condition only on realized full-forward count, using 48 independent fixed-seed clock samples per window and budget.','',
    '|Target period|Policy / reference|Actual calls|ATE, common|ATE, self-fit|RPE trans.|RPE rot.|Depth disagreement|Changed clips/scenes|Paired clips/scenes|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for H in [6,8]:
        for arm,base,exact in [('age','stock',False),('clock','stock',False),('current','stock',False),('current','age',False),('current','clock',False),('current','clock',True),('current','random',True),('current','lag',False),('current','previous',False),('early','clock',False),('late','clock',False)]:
            d=find(H,arm,base,exact);r=d['ratios']
            out.append('|'+str(H)+'|'+arm+' / '+base+(' (exact calls)' if exact else '')+'|'+('|'.join(f'{r[k]:.3f}' for k in KEYS))+f'|{d["changed_clips"]}/{d["changed_scenes"]}|{d["clips"]}/{d["scenes"]}|')
    out.extend(['','## Conditionally movable scenes','','Many indoor and some KITTI windows are completely fixed by mandatory writes. Separate changed-window deltas avoid disguising the effect by the constant cases. Two windows from the same scene count as one scene. For equal-weight scene ratios each scene includes both windows, even if only one had a changed route.','',
        '|Period|Scene|Full calls, model / clock|RPE trans. ratio|RPE rot. ratio|Common ATE ratio|Depth ratio|Windows with altered choices|','|---|---|---:|---:|---:|---:|---:|---:|'])
    for H in [6,8]:
        for sc,v in find(H,'current','clock')['scene_ratios'].items():
            a=[d for d in rows if d['scene']==sc and d['H']==H and d['mode']=='current'];b=[d for d in rows if d['scene']==sc and d['H']==H and d['mode']=='clock']
            n=sum(d['mask']!=next(r['mask'] for r in b if d['clip']==r['clip']) for d in a)
            if n:out.append(f'|{H}|{sc}|{sum(x["nfull"] for x in a)} / {sum(x["nfull"] for x in b)}|{v["rpe_translation_m"]:.3f}|{v["rpe_rotation_deg"]:.3f}|{v["ate_common_m"]:.3f}|{v["depth"]:.3f}|{n}/{len(a)}|')
    passed=[]
    for H in [6,8]:
        d=find(H,'current','clock');r=d['ratios'];rx=find(H,'current','random',True)['ratios'];rl=find(H,'current','lag')['ratios']
        passed.append(bool(r['rpe_rotation_deg']<=.97 and r['rpe_translation_m']<=.97 and r['nfull']<=1.01 and r['depth']<=1.02 and r['ate_common_m']<=1.02 and d['changed_scenes']>=3 and all(rx[k]<1 and rl[k]<1 for k in ['rpe_rotation_deg','rpe_translation_m'])))
    out.extend(['','## Decision','',f'Frozen promotion test passed at H6/H8: {passed[0]} / {passed[1]}. Criteria were registered in locked.json before holdout scoring.'])
    (O/'summary.json').write_text(json.dumps(summary,indent=2))
    (O/'report.md').write_text('\n'.join(out)+'\n')
    print('\n'.join(out[10:27]));print('passed',passed)
if __name__=='__main__':main()
