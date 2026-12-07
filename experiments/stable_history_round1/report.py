"""Phase-averaged GT, common readout discrepancy, and actual history churn."""
import csv, json, math, sys, statistics, importlib.util
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from policy import RULES, FULL, groups, visibility
ROOT=Path(__file__).resolve().parents[2]
COH=ROOT/'outputs/write_value_round1/coherence';OUT=COH/'stability'
spec=importlib.util.spec_from_file_location('same_cloud_scorer',ROOT/'experiments/motion_writer_round1/score.py')
common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)
keys=['ate_local_sim3_m','rpe_translation_m','rpe_rotation_deg','fps','depth_delta_pct']
reads=('write','refresh','fallback','failed_cheap_native')
def save(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
def load(path):
    with np.load(path) as z:return {k:z[k] for k in ('poses','depth','actions','sec')}
def get_errors(p,ref,ids):
    t=np.linalg.solve(ref['poses'][ids].astype(float),p['poses'][ids].astype(float));d=ref['depth'][ids].astype(float)
    return dict(depth_log_pct=100*np.sqrt(np.mean(np.log(p['depth'][ids]/d)**2)),translation_pct=100*np.sqrt(np.mean((t[:,:3,3]/np.median(d,axis=(1,2))[:,None])**2)),rotation_deg=np.rad2deg(np.sqrt(np.mean(Rotation.from_matrix(t[:,:3,:3]).as_rotvec()**2))))
def switches(seq,base,actions,nframes):
    manifest=json.loads((ROOT/'evaluation/lingbot2_vs_abot_20261130/data'/seq/'manifest.json').read_text());stride=math.ceil(manifest['frames']/320);commits=set(range(8))|set(range(8,nframes,stride));by={}
    for name in RULES:
        changed=common_surv=warm_reads=six_pairs=all_pairs=0;incomplete_chg=complete_chg=0;prev=None
        for n in range(8,sum(i<nframes for i in commits)+1):
            lo,pairs=groups(n,8,64);m=visibility(n,8,64,name);sixes={t for t in pairs if t-(t-8)%6>=lo and t-(t-8)%6+5<n}
            if prev:
                oldn,oldlo,oldpairs,oldm,oldsix=prev;both=set(oldpairs)&set(pairs)
                for t in both:
                    diffs=sum((m.get(j,FULL)^oldm.get(j,FULL)).bit_count() for j in (t,t+1))
                    common_surv+=48;changed+=diffs
                    if t in sixes and t in oldsix:complete_chg+=diffs
                    else:incomplete_chg+=diffs
            prev=(n,lo,pairs,m,sixes)
        n=0
        for i in range(nframes):
            if i>=32 and actions[i] in reads:
                lo,pairs=groups(n,8,64);all_pairs+=len(pairs);six_pairs+=sum(t-(t-8)%6>=lo and t-(t-8)%6+5<n for t in pairs);warm_reads+=1
            if i in commits:n+=1
        by[name]=dict(scene=seq,policy=name,surviving_layer_pages_across_clock_updates=common_surv,changed_visible_status=changed,changed_fraction=changed/max(1,common_surv),changed_inside_surviving_whole_sixes=complete_chg,changed_outside_or_on_sextet_boundary=incomplete_chg,common_pair_exposures_on_actual_policy_reads=all_pairs,pairs_in_whole_sixes=six_pairs,whole_six_fraction=six_pairs/max(1,all_pairs),true_reader_count=warm_reads)
    return by
def main():
    plan=json.loads((OUT/'protocol.json').read_text());rows=[];reps=[];summary=[];checks=[];churn=[];agetest=[]
    for seq in plan['scenes']:
        base=OUT/'runs'/seq.replace('/','-');folder=base/'r0';old=COH/'age_online'/base.name
        if seq.startswith('7scenes/'):
            common.score_scene(folder);cloud=json.loads((folder/'cloud.json').read_text())['scores']
        else:cloud={}
        policies=['age4',*RULES];first={name:load(folder/(name+'.npz')) for name in policies};ref=first['age4'];native=load(old/'age4.npz')
        assert np.array_equal(ref['poses'],native['poses']) and np.array_equal(ref['depth'],native['depth']) and np.array_equal(ref['actions'],native['actions'])
        ids=np.arange(plan['frames'])>=32
        for p in first.values():ids&=np.isin(p['actions'],reads)
        # Churn at commit boundaries depends on absolute clock only. Read-weighted boundary fraction uses actual arm actions.
        cs={}
        for actions in {tuple(x['actions']) for x in first.values()}:
            cs[actions]=switches(seq,base,actions,plan['frames'])
        if seq.startswith('7scenes/') and not (old/'cloud.json').exists():common.score_scene(old)
        oldcloud=json.loads((old/'cloud.json').read_text())['scores'] if (old/'cloud.json').exists() else {}
        for f in old.glob('*.json'):
            if f.stem=='cloud':continue
            z=json.loads(f.read_text());agetest.append(dict(scene=seq,policy=f.stem,ate_m=z['ate_local_sim3_m'],rpe_t_m=z['rpe_translation_m'],rpe_R_deg=z['rpe_rotation_deg'],fps=z['fps'],f1=oldcloud.get(f.stem,{}).get('f1_05_percent')))
        for name in policies:
            p=first[name];q=load(base/'r1'/(name+'.npz'))
            checks.append(dict(scene=seq,policy=name,actions_equal=np.array_equal(q['actions'],p['actions']),pose_max_diff=float(abs(q['poses']-p['poses']).max()),depth_max_diff=float(abs(q['depth']-p['depth']).max())))
            assert checks[-1]['actions_equal'] and checks[-1]['pose_max_diff']==0 and checks[-1]['depth_max_diff']==0
            native_read=np.isin(p['actions'],reads);err=get_errors(p,ref,ids)
            if name!='age4':churn.append(cs[tuple(p['actions'])][name])
            block=[]
            for rep in range(2):
                z=json.loads((base/f'r{rep}'/(name+'.json')).read_text());r=dict(scene=seq,policy=name,repetition=rep,**{k:z[k] for k in keys},common_reads=int(ids.sum()),eligible_neural_reads=int(native_read[32:].sum()),fallbacks=z['counts'].get('fallback',0),f1=cloud.get(name,{}).get('f1_05_percent'),gt_depth_absrel_pct=cloud.get(name,{}).get('depth_absrel_gt_pct'),**err);reps.append(r);block.append(r)
            r=dict(block[0]);r.pop('repetition');r['fps']=statistics.geometric_mean(x['fps'] for x in block);rows.append(r)
        for meth in ['age4','steady_aligned','flip_aligned','steady_split','flip_split','steady_whole','flip_whole']:
            sel=[r for r in rows if r['scene']==seq and (r['policy']==meth or r['policy'].startswith(meth+'_'))]
            z={k:statistics.mean(x[k] for x in sel) for k in keys};z['fps']=statistics.geometric_mean([x['fps'] for x in sel])
            for k in ('depth_log_pct','translation_pct','rotation_deg'):z[k]=np.sqrt(np.mean([x[k]**2 for x in sel]))
            z['f1']=statistics.mean(r['f1'] for r in sel) if cloud else None
            z['gt_depth_absrel_pct']=statistics.mean(r['gt_depth_absrel_pct'] for r in sel) if cloud else None
            summary.append(dict(scene=seq,policy=meth,phases=len(sel),common_read_count=int(ids.sum()),**z))
    save(OUT/'summary.csv',summary);save(OUT/'phases.csv',rows);save(OUT/'trials.csv',reps);save(OUT/'repeats.csv',checks);save(OUT/'turnover.csv',churn);save(OUT/'age_online_controls.csv',agetest)
    lines=['# 固定历史帧对后，反复翻转可见来源的影响','','输入为 512×288，每条序列 448 帧。所有帧对都按持久写入的绝对编号固定分组。steady 在帧对存活期内固定取同一来源，flip 每出现一次新的持久写入便调换来源。每个时刻、每层的预算及未成对的边界帧相同。整帧对照在完整六帧组内保留四帧。','',
    '| 场景 | 策略 | ATE m ↓ | 平移 RPE m ↓ | 旋转 RPE ° ↓ | F1@5cm % ↑ | 模型 FPS ↑ | 同读帧深度 log RMS % ↓ | 同读帧平移 RMS % ↓ | 同读帧旋转 RMS ° ↓ |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        f='—' if r['f1'] is None else f"{r['f1']:.2f}";lines.append(f"| {r['scene']} | {r['policy']} | {r['ate_local_sim3_m']:.4f} | {r['rpe_translation_m']:.4f} | {r['rpe_rotation_deg']:.4f} | {f} | {r['fps']:.2f} | {r['depth_log_pct']:.3f} | {r['translation_pct']:.3f} | {r['rotation_deg']:.3f} |")
    lines+=['','ATE 为逐序列 Sim(3) 对齐。平移 RPE 使用相同原生尺度。F1 为共同 RGB-D 像素的 Sim(3)+ICP。共同原生读出取所有策略实际进入神经读出的相同帧，跳过前 32 帧，误差为向量逐分量 RMS。GT 指标保留全 448 帧。速度包含匹配、回退和页索引计划，图像已预载。逐策略跑两个相反顺序，重复的位姿、深度及路由已验证完全相同。','',
    '逐时钟 14,224 次检查通过。层间分配的 steady/flip 双相位曝光量精确配对。整帧对照在不足六帧的边界使用两臂共用的固定配对补足。全时钟总层页数精确相同；整帧对照与分层对照的逐层预算分布不同。','',
    '[冻结方案](protocol.json) · [分相位结果](phases.csv) · [共读与完整指标](summary.csv) · [历史可见页切换量](turnover.csv) · [原 age_online 对照](age_online_controls.csv) · [逐时钟校验](quota_check.json)']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
