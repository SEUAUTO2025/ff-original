"""Paired single-card time and geometry for the entire frozen method and its individual components."""
import csv,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/write_value_round1/combined'
sys.path.insert(0,str(ROOT/'experiments/relay_round1'))
from live_score import indoor
def write(name,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def main():
    paths=sorted(OUT.glob('*/r*/*.json'));plan=json.loads((OUT/'plan.json').read_text());assert len(paths)==len(plan['cases'])*len(plan['arms'])*2
    rows=[json.loads(p.read_text()) for p in paths]
    for split,seq,n in plan['cases']:
        if seq.startswith('7scenes/'):indoor(paths,rows,seq=seq,filename=seq.replace('/','-')+'_geometry.csv',outdir=OUT)
    write('all_runs.csv',rows)
    stage_rows=[]
    for path,r in zip(paths,rows):
        with np.load(path.with_suffix('.npz')) as z:times=z['times'][32:];act=z['actions'][32:]
        vals=dict(seq=r['seq'],arm=r['policy'],rep=r['rep'],hot=len(act),input_ms=1000*times[:,0].mean(),return_ms=1000*times[:,2].mean())
        stages=dict(ordinary_match=('match',),ordinary_fallback=('fallback',),planned_dense_read=('dense_read',),native_dense_write=('dense_write','cap_dpt_write','coverage_dpt_write'),projected_depth_write=('warp_write',))
        for tag,actions in stages.items():
            hit=np.isin(act,actions);vals[tag+'_ms_per_output']=1000*times[hit,1].sum()/len(act);vals[tag+'_events']=int(hit.sum())
        assert sum(vals[k+'_events'] for k in stages)==len(act)
        stage_rows.append(vals)
    write('cost_by_stage.csv',stage_rows);summary=[]
    for label,seq,n in plan['cases']:
        for arm in plan['arms']:
            q=sorted([r for r in rows if r['seq']==seq and r['policy']==arm],key=lambda r:r['rep'])
            assert len(q)==2
            get=lambda k,defv=None:float(np.mean([x.get(k,defv) for x in q]))
            fps=lambda k:float(1/np.mean([1/x[k] for x in q]))
            res=dict(seq=seq,split=label,n=n,arm=arm,fps=fps('system_fps'),pipeline_fps=fps('pipeline_fps'),fps0=q[0]['system_fps'],fps1=q[1]['system_fps'],read_ms=get('decode_upload_ms'),processing_ms=get('model_tracking_ms'),delivery_ms=get('delivery_ms'),
                ate=get('ate_common_m'),ate_sim3=get('ate_local_sim3_m'),rpe_t=get('rpe_translation_m'),rpe_r=get('rpe_rotation_deg'),f1_5=get('f1_5cm',np.nan),f1_25=get('f1_25cm',np.nan),gtdepth=get('depth_absrel_gt_pct',np.nan),
                fallback=float(np.mean([x['counts'].get('fallback',0) for x in q])),opportunities=get('write_opportunities'),warp=get('warp_success'),coverage_dpt=float(np.mean([x['counts'].get('coverage_dpt_write',0) for x in q])),agecap_dpt=float(np.mean([x['counts'].get('cap_dpt_write',0) for x in q])),
                dpt=get('dpt_forward_calls'),nonnative_ordinary=get('ordinary_nongenuine_donor'),max_ordinary_age=get('ordinary_max_true_3d_age'),native_write_error=get('native_commit_pose_diff'),peak_gib=get('peak_alloc_gib'))
            summary.append(res)
    write('per_scene.csv',summary);paired=[]
    for label,seq,n in plan['cases']:
        g={r['arm']:r for r in summary if r['seq']==seq};a=g['a8_relay_half']
        for k,b in g.items():
            if k==a['arm']:continue
            paired.append(dict(seq=seq,split=label,baseline=k,fps=a['fps']/b['fps'],fps0=a['fps0']/b['fps0'],fps1=a['fps1']/b['fps1'],
                pipeline=a['pipeline_fps']/b['pipeline_fps'],ate=a['ate']/b['ate'],ate_sim3=a['ate_sim3']/b['ate_sim3'],rpe_t=a['rpe_t']/b['rpe_t'],rpe_r=a['rpe_r']/b['rpe_r'],
                deltaF1_5=a['f1_5']-b['f1_5'],deltaF1_25=a['f1_25']-b['f1_25'],deltaDepth=a['gtdepth']-b['gtdepth']))
    write('paired.csv',paired);overview=[]
    for subset in ('primary','transfer','all'):
        for baseline in plan['arms'][:-1]:
            rr=[r for r in paired if r['baseline']==baseline and (subset=='all' or r['split']==subset)]
            gm=lambda k:float(np.exp(np.mean(np.log([r[k] for r in rr]))))
            finite=lambda k:float(np.mean([r[k] for r in rr if np.isfinite(r[k])]))
            overview.append(dict(subset=subset,baseline=baseline,clips=len(rr),fps=gm('fps'),pipeline=gm('pipeline'),ate=gm('ate'),ate_sim3=gm('ate_sim3'),rpe_t=gm('rpe_t'),rpe_r=gm('rpe_r'),deltaF1_5=finite('deltaF1_5'),deltaF1_25=finite('deltaF1_25'),deltaDepth=finite('deltaDepth'),
                faster_both_orders=sum(r['fps0']>1 and r['fps1']>1 for r in rr)))
    write('summary.csv',overview)
    tx=['# 二维接力与隔次深度读出的组合实验','',
    '方法使用 512×288 原图，所有永久写入都保留真实 24 对主干和相机头。普通帧的三维地标始终来自上一次真正运行 DPT 的图像，二维匹配位置逐帧接力。每隔一个 Uniform320 计划写入，使用真实神经位姿投影上一次真实深度；几何覆盖和正置信支持均达到 0.8 才直接输出。超出真实三维参考最大年龄时在同次主干计算 DPT。真正 DPT 与正常回退都会重建三维参考；运输成功的深度只用于该帧输出，以前的三维点和 ID 保持可追溯。','',
    '原版 directwarp 会把运输深度重新检测成三维点。legacy 消融复现这一行为。其余 half 消融与组合使用同一真实三维参考和年龄限制。A4/A8 是真实深度锚的最长匹配跨度。每种策略正反序各跑一次，从文件读取、解码、上传、全部推理和跟踪，到位姿、编码、内参、完整深度与深度置信返回 CPU，均计入端到端 FPS。前 32 帧不计时，几何评估使用全部帧。','',
    '|组合相对各对照，六场景等权|端到端倍数|模型＋跟踪倍数|公共 ATE 比值|独立 Sim(3) ATE 比值|平移 / 旋转 RPE 比值|两室内 F1@5 / @25cm 变化（百分点）|两次都更快的场景|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in overview:
        if r['subset']=='all':
            tx.append('|{}|{:.3f}×|{:.3f}×|{:.3f}|{:.3f}|{:.3f} / {:.3f}|{:+.2f} / {:+.2f}|{}/6|'.format(r['baseline'],r['fps'],r['pipeline'],r['ate'],r['ate_sim3'],r['rpe_t'],r['rpe_r'],r['deltaF1_5'],r['deltaF1_25'],r['faster_both_orders']))
    tx+=['','|片段（原始帧数）|Key4→组合端到端 FPS|模型＋跟踪 FPS|公共 ATE m|平移 RPE m|旋转 RPE°|F1@5cm / @25cm，Key4→组合|','|---|---:|---:|---:|---:|---:|---:|']
    for label,seq,n in plan['cases']:
        g={r['arm']:r for r in summary if r['seq']==seq};a,b=g['a8_relay_half'],g['a4_direct']
        pair=lambda k,p=3:f'{b[k]:.{p}f}→{a[k]:.{p}f}'
        f1=pair('f1_5',2)+' / '+pair('f1_25',2) if np.isfinite(a['f1_5']) else '—'
        tx+=['|'+seq+f'（{n}）|'+ '|'.join([pair('fps',2),pair('pipeline_fps',2),pair('ate'),pair('rpe_t'),pair('rpe_r'),f1])+'|']
    tx+=['','|六场景等权，逐步增加一个组件|端到端速度倍数|主干、读出与跟踪速度倍数|公共 ATE 比值|平移 / 旋转 RPE 比值|','|---|---:|---:|---:|---:|']
    for text,first,second in [('直接匹配的最长跨度从 4 到 8','a4_direct','a8_direct'),('保持 A8，二维轨迹改为逐帧接力','a8_direct','a8_relay'),('保持 A8 接力，在隔次写入时尝试运输深度','a8_relay','a8_relay_half'),('原 Key4 到 A8 接力，永久写入均计算 DPT','a4_direct','a8_relay')]:
        left={r['seq']:r for r in summary if r['arm']==first};right={r['seq']:r for r in summary if r['arm']==second}
        ratio=lambda k:np.exp(np.mean([np.log(right[s][k]/left[s][k]) for s in left]))
        tx.append(f"|{text}|{ratio('fps'):.3f}×|{ratio('pipeline_fps'):.3f}×|{ratio('ate'):.3f}|{ratio('rpe_t'):.3f} / {ratio('rpe_r'):.3f}|")
    tx+=['','|组合运行|隔次写入候选|成功运输|触达真锚年龄后运行 DPT|覆盖或正置信不足后运行 DPT|普通帧回退|普通帧使用非真实深度参考|','|---|---:|---:|---:|---:|---:|---:|']
    for q in summary:
        if q['arm']=='a8_relay_half':tx+=['|'+q['seq']+'|'+ '|'.join(str(int(q[k])) for k in ['opportunities','warp','agecap_dpt','coverage_dpt','fallback','nonnative_ordinary'])+'|']
    tx+=['','每少算一次写入深度，保留的真实三维参考就更老。下表比较相同 A8 二维接力的两条闭环，统计允许写入时使用投影后，各处实际增加或减少的计算。普通回退和到龄读出都会调用一次主干与 DPT。','',
         '|片段|组合 / 仅接力系统倍数|写入时成功省 DPT|新增普通回退|新增到龄读出|全片 DPT 调用净减少|','|---|---:|---:|---:|---:|---:|']
    for _,seq,_ in plan['cases']:
        g={r['arm']:r for r in summary if r['seq']==seq};a,b=g['a8_relay_half'],g['a8_relay']
        raw={r['policy']:r for r in rows if r['seq']==seq and r['rep']==0}
        read_delta=raw['a8_relay_half']['counts'].get('dense_read',0)-raw['a8_relay']['counts'].get('dense_read',0)
        tx.append(f"|{seq}|{a['fps']/b['fps']:.3f}×|{a['warp']:.0f}|{a['fallback']-b['fallback']:+.0f}|{read_delta:+d}|{b['dpt']-a['dpt']:+.0f}|")
    tx+=['','KITTI09、Pumpkin、Colosseo 各 448 帧，KITTI05、Heads、Ciampino 各 384 帧。整个组合使用同一组预先固定的规则。部分视频曾用于验证单个组件，这些结果代表组合的新测试。室内使用独立已配准 RGB-D，相同像素与帧采样，估计和真值点云单独用 Sim(3)＋ICP 对齐后计算 F1。六段结果尚不等同完整数据集。完整正反序细表、深度误差、三维来源与掩码记录见同目录。']
    (OUT/'report.md').write_text('\n'.join(tx)+'\n');(OUT/'scoring_done').touch()
if __name__=='__main__':main()
