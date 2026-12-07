from pathlib import Path
import json,csv,sys,importlib.util
import numpy as np
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/write_value_round1/prefix'
source=ROOT/'experiments/motion_writer_round1/score.py';spec=importlib.util.spec_from_file_location('motion_common_score',source);common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)
common.DEST=OUT

def reader_cost(arr):return np.mean(np.asarray(arr)@np.array([1.,1.,4.]))

def report():
    gate=json.loads((OUT/'frozen.json').read_text());data=[];status={}
    for path in sorted((OUT/'diagnostic').glob('*.json'))+sorted((OUT/'natural').glob('*.json')):
        for d in json.loads(path.read_text()):
            out={k:reader_cost(v) for k,v in d['errors'].items()};f=d['features'];score=None if f is None else float(np.clip((np.asarray(f)-gate['mean'])/gate['std'],-4,4)@gate['coef'])
            fold='development' if d['seq'] in ['kitti/09','7scenes/chess','vbr/diag_train0_processed_aligned'] else 'holdout'
            fold+=(' with intervening writes' if path.parent.name=='natural' else ' fixed history')
            for k,v in d['errors'].items():
                a=np.array(v).mean(0);data.append(dict(seq=d['seq'],frame=d['frame'],split=fold,visibility=k,depth_pct=a[0],position_pct=a[1],angle_deg=a[2],cost=out[k],causal_gate_score=score))
            status.setdefault(fold,[]).append(dict(**out,score=score,seq=d['seq'],frame=d['frame']))
    with (OUT/'per_event.csv').open('w') as f:
        wr=csv.DictWriter(f,list(data[0]));wr.writeheader();wr.writerows(data)
    verify=json.loads((OUT/'verification.json').read_text())
    lines=['# Same-write layer attribution and prefix-only memory','','The layer group refers exclusively to the spatial patch K/V of the one true write T. All diagnostic special tokens, camera state and all other historical writes are genuine. Readouts at T+1, T+4, T+8 do not mutate the history. Summaries report ratios after averaging the three readouts within the same event.','',
           '| Split | Matching events / all | Only first 8 / none | Only middle 8 / none | Only deepest 8 / none | First 16 / none | Correlation of forecast with benefit of first 16 |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for split,rows in status.items():
        vals=[np.mean([r[m]/max(1e-8,r['none']) for r in rows]) for m in ['shallow','middle','deep','no_deep']]
        ok=[r for r in rows if r['score'] is not None];benefit=[np.log((r['none']+.01)/(r['no_deep']+.01)) for r in ok]
        rho=spearmanr([r['score'] for r in ok],benefit).statistic if len(ok)>1 else np.nan
        lines.append(f"| {split} | {len(ok)}/{len(rows)} | "+' | '.join(f'{v:.3f}' for v in vals)+f' | {rho:.3f} |')
    mechanisms={}
    for kind in ('fixed history','with intervening writes'):
        train=status.get('development '+kind,[]);hold=status.get('holdout '+kind,[])
        if not train or not hold:continue
        groups=('shallow','middle','deep')
        fixed=min(groups,key=lambda b:np.mean([e[b]/max(e['none'],1e-8) for e in train]));vals=[]
        for e in hold:
            best=min(groups,key=lambda b:e[b]);vals.append(dict(seq=e['seq'],frame=e['frame'],fixed=fixed,best=best,best_over_fixed=e[best]/max(e[fixed],1e-8),first16_over_none=e['no_deep']/max(e['none'],1e-8)))
        mechanisms[kind]=dict(training_fixed_best=fixed,mean_holdout_oracle_over_fixed=float(np.mean([d['best_over_fixed'] for d in vals])),best_group_counts={b:sum(d['best']==b for d in vals) for b in groups},events=vals)
    (OUT/'band_oracle.json').write_text(json.dumps(mechanisms,indent=2))
    from opportunity import evaluate
    bounds=evaluate()
    lines+=['','Equal budget diagnostic per sequence: for the same four native writes, choose two to retain their first 16 pairs and two to omit all spatial memory. Six possible assignments give the exact randomized reference and same-cost hindsight minimum. Sequence level figures average ratios relative to that random reference. Sorting the frozen causal scores across all four events is diagnostic only because future scores are not available live. The online gate below instead uses threshold and a causal token budget.','','| Held-out evidence | Fixed first 8 | Random 16/0 | Hindsight 16/0 | Frozen relative ranking | Frozen absolute ranking |','| --- | ---: | ---: | ---: | ---: | ---: |']
    for kind in ['diagnostic','natural']:
        band=[r for r in bounds if r['kind']==kind and r['split']=='holdout']
        lines.append(f"| {kind} | "+' | '.join(f'{np.mean([r[k] for r in band]):.3f}' for k in ['fixed8','random','oracle','frozen_score_sort','frozen_abs_sort'])+' |')
    lines+=['',f"All 24 layer K/V pairs in the full-prefix implementation matched sampled native patch and special entries exactly (max difference {verify['max_sampled_kv_error']:.3g}). Filling a correctly hidden physical page with NaN left the native pose and depth identically unchanged.",'',
        '## Online rollout','','Age4 is native. On a successful cheap write all policies except Age4 emit the same kind of registered PnP output. Fixed k does only the encoder and the first k native layer pairs, with no prediction heads at those events. Missing deep spatial pages are excluded from attention. Missing special values and camera banks use the last true donor and last available bank. Every route pays for its actual acquisition, encoding, routing and masking.','']
    for split in ('test','third','retest'):
        lines+=['',f'### {split}','','| Sequence | Write policy | Total executed cheap prefix pairs | FPS | × Age4 | ATE m | Adjacent translation m | Adjacent rotation ° | F1@5cm |','| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for f in sorted((OUT/split).glob('*')):
            a=json.loads((f/'age4.json').read_text());cloud=f/'cloud.json';gt=json.loads(cloud.read_text())['scores'] if cloud.exists() else {}
            for mode in ('age4','native_matched','skip','clock','fixed0','fixed4','fixed8','fixed12','fixed16','fixed24','exactcamera','exactpose','exactwarp','directwarp','directwarp_all','onlysp8','onlypatch8','onlysp24','nativespecial','burst','burst12','spread','random','gate','gate_abs','inverse'):
                m=f/(mode+'.json');e=f/(mode+'.events.json');
                if not m.exists():continue
                r=json.loads(m.read_text());ne=sum(x[2] for x in json.loads(e.read_text())) if e.exists() else None;f1=gt.get(mode,{}).get('f1_05_percent')
                lines.append(f"| {a['seq']} | {mode} | {ne if ne is not None else '—'} | {r['fps']:.2f} | {r['fps']/a['fps']:.3f} | {r['ate_local_sim3_m']:.4f} | {r['rpe_translation_m']:.4f} | {r['rpe_rotation_deg']:.4f} | {f'{f1:.2f}' if f1 is not None else '—'} |")
    lines+=['','The aggregate diagnostic score weights relative depth (%), relative pose translation (% of scene depth), and pose orientation (degrees ×4). The prefix schedule controls govern only successful cheap writes; check realized prefix-pair counts in the table when comparing frame budgets. Equal prefix-pair counts can have different wall times because burst pays for fewer encoder calls. Timing is synchronized preregistered warm-state model latency on uploaded RGB, one pass per cell.']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    for split in ('test','third','retest'):
        for p in (OUT/split).glob('7scenes-*'):common.score_scene(p)
    common.tables();report()
    from pareto import evaluate as pareto
    pareto()
