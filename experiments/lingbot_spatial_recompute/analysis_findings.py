"""Publish paired native-resolution evidence and maintain it while the GPU queues run."""
import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np

OUT=Path(__file__).resolve().parents[2]/'outputs/lingbot_spatial_recompute'
NATIVE='fast_region.native'
SINGLE='differential.temporal_first_512'
DOUBLE='differential.temporal_two_512'
TERMINAL={'finished','finished_with_errors','error'}
DATASETS={'kitti':'KITTI','vbr':'VBR','7scenes':'7Scenes'}
BASE_FIELDS=('raw_ids','commit_ids','sequence','frames','warmup_start')
PROBE_FIELDS=BASE_FIELDS+('schedule','resolution','manifest','eager')
SYNC_NAMES=('status.json','lightweight_status.json')
def read(path):return json.loads(path.read_text())
def fmt(v,n=3):return '—' if v is None else f'{v:.{n}f}'
def signed(v,n=3):return '—' if v is None else f'{v:+.{n}f}'
def mean(values):return float(np.mean(values))
def field_avg(rows,key):return mean([float(r[key]) for r in rows if r.get(key) not in ('',None)])
def label(p):
    return {NATIVE:'原版',SINGLE:'单段复用',DOUBLE:'双段复用'}.get(p,p.removesuffix('_512').replace('sparse_recompute.','稀疏 ').replace('lightweight_patch.','通道 ').replace('rollout_correct.','误差传播 '))
def table(lines,head,rows):
    if not rows:return
    lines.extend(['','| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |'])
    lines.extend('| '+' | '.join(map(str,r))+' |' for r in rows)
def stamp(p):
    return p.stat().st_mtime_ns if p.exists() else 0
def arr_ok(a,b):
    if a.dtype!=b.dtype or a.shape!=b.shape:return False
    return np.ascontiguousarray(a).tobytes()==np.ascontiguousarray(b).tobytes()
def pairs_ref(meta,ref,probe):
    return all(meta.get(k)==ref.get(k) for k in (PROBE_FIELDS if probe else BASE_FIELDS))

@lru_cache(maxsize=5000)
def equality(folder,native,probe,revision):
    folder,native=Path(folder),Path(native)
    m,b=read(folder/'meta.json'),read(native/'meta.json')
    if not pairs_ref(m,b,probe) or (probe and b['resolution']!=[512,288]):
        raise ValueError(f'Cannot pair schedules at {folder}')
    raw=np.asarray(m['raw_ids']); keep=np.isin(raw,m['commit_ids'])
    a=np.load(folder/'poses.npy',mmap_mode='r')[keep];n=np.load(native/'poses.npy',mmap_mode='r')[keep]
    poses=arr_ok(a,n)
    da,db=folder/'depth_samples.npz',native/'depth_samples.npz'
    if da.exists()!=db.exists():raise ValueError(f'Unpaired depth archive at {folder}')
    nd=0;exact=None;maxz=None
    if da.exists():
        with np.load(da) as ax,np.load(db) as bx:
            ia,ib=ax['ids'],bx['ids']
            if not np.array_equal(ia,ib):raise ValueError(f'Unpaired depth frame IDs at {folder}')
            mask=np.isin(ia,m['commit_ids']);nd=int(mask.sum())
            if nd:
                q,r=ax['depth'][mask],bx['depth'][mask]
                exact=arr_ok(q,r);maxz=float(np.max(np.abs(q.astype(float)-r)))
    return dict(pose=poses,n=int(keep.sum()),depth=exact,d=nd,maxpose=float(np.max(np.abs(a.astype(float)-n))) if len(a) else None,maxz=maxz)

def per_pair(folder,native,probe):
    files=['meta.json','poses.npy','depth_samples.npz']
    rev=tuple(stamp(d/f) for d in (folder,native) for f in files)
    return equality(str(folder),str(native),probe,rev)

def metrics(r):
    return [float(r[k]) for k in ('ate_m','rpe_translation_m','rpe_rotation_deg')]+([-float(r['f1_5cm_pct'])] if r.get('f1_5cm_pct') else [])
def dominates(a,b):
    return float(a['fps'])>float(b['fps']) and all(u<=v for u,v in zip(metrics(a),metrics(b)))
def agg(rows):
    return dict(fps=sum(int(r['frames']) for r in rows)/sum(int(r['frames'])/float(r['fps']) for r in rows),
                ate=field_avg(rows,'ate_m'),rt=field_avg(rows,'rpe_translation_m'),rr=field_avg(rows,'rpe_rotation_deg'),
                f1=field_avg(rows,'f1_5cm_pct') if rows[0].get('f1_5cm_pct') else None)
def suite_name(group):
    suite,frames,rep=group.split('_')
    return f"{dict(dev='开发',transfer='跨场景验证',test='独立确认').get(suite,suite)} {frames} 帧，第 {rep[1:]} 轮"
def ds_name(scene):return DATASETS.get(scene.split('/')[0],scene.split('/')[0])
def shortscene(scene):return scene.split('/',1)[1].removesuffix('_processed_aligned')

def real_results(out,verify):
    rows=[]
    metrics_file=out/'metrics.csv'
    if metrics_file.is_file():
        with metrics_file.open() as f:rows=list(csv.DictReader(f))
    by=defaultdict(lambda:defaultdict(dict))
    for r in rows:
        by[r['group'],ds_name(r['scene'])][r['policy']][r['scene']]=r
    complete=[];baseline=[];winners=[];count_candidates=0;counts=defaultdict(int)
    for (group,ds),pols in sorted(by.items()):
        n,s=pols.get(NATIVE,{}),pols.get(SINGLE,{})
        if not n:continue
        expect={'dev':{'KITTI':1,'7Scenes':1},'transfer':{'KITTI':1,'7Scenes':1,'VBR':1},'test':{'KITTI':2,'7Scenes':2,'VBR':1}}
        attached=expect.get(group.split('_')[0],{}).get(ds,len(n))
        for pol,rs in pols.items():
            for scene,r in rs.items():
                if pol==NATIVE or scene not in n:continue
                a=out/'runs'/group/pol/scene;b=out/'runs'/group/NATIVE/scene
                flags=per_pair(a,b,False)
                verify.append(('真实推理',ds,group,pol,scene,flags))
        if len(n)!=attached or s.keys()!=n.keys():continue
        base=agg(list(s.values()));native=agg(list(n.values()))
        baseline.append([suite_name(group),ds,'、'.join(shortscene(x) for x in sorted(n)),
                         f"{native['fps']:.2f} → {base['fps']:.2f}",f"{native['ate']:.3f} → {base['ate']:.3f}",
                         f"{native['rr']:.3f} → {base['rr']:.3f}",f"{native['f1']:.2f} → {base['f1']:.2f}" if base['f1'] is not None else '—'])
        for pol,rs in sorted(pols.items()):
            if pol in (NATIVE,SINGLE) or rs.keys()!=s.keys():continue
            a=agg(list(rs.values()))
            won=sum(dominates(r,s[k]) for k,r in rs.items());counts[group,ds]+=1;count_candidates+=1
            full=won==len(s)
            if full:winners.append((group,ds,pol))
            complete.append((group,ds,[label(pol),f"{a['fps']:.2f}",f"{a['fps']/base['fps']:.3f}×",
                  signed(a['ate']-base['ate']),signed(a['rt']-base['rt']),signed(a['rr']-base['rr']),
                  signed(a['f1']-base['f1'],2) if a['f1'] is not None else '—',f'{won}/{len(s)}']))
    lines=['## 真实推理','', '“原版”指完整 LingBot 网络在原生 512×288 下运行，所有方法共用等价的分页缓存写入优化和原始输出头。候选与单段复用的速度比衡量同分辨率、同工程基线下的算法收益。FPS 是模型推理吞吐。每段先预热 64 帧。同组同数据集的片段等权汇总精度，FPS 按总帧数除以总推理时间计算。真实推理的 7Scenes F1@5cm 使用提交帧的相机中心估计 Sim(3)。']
    if baseline:
        table(lines,['实验','数据集','序列','FPS 原版 → 单段','ATE m 原版 → 单段','旋转 RPE ° 原版 → 单段','F1@5cm % 原版 → 单段'],baseline)
    if not complete:
        lines+=['','还没有可以和单段复用完整配对的候选。'];return lines,{}
    lines+=['','下表比较每个方法与同片段的单段复用。差值为候选减单段。ATE、平移及旋转 RPE 越低越好，7Scenes F1 越高越好。「同时胜出」要求该片段 FPS 提升，且上述适用精度指标均持平或改善。一次计时的微小差异需结合重复轮次。']
    if winners:
        lines+=['','观察到该组所有片段同时胜出的组合有 '+ '；'.join(f'{suite_name(g)} {ds} {label(p)}' for g,ds,p in winners)+'。']
    else:lines+=['',f'已完成的 {count_candidates} 个“候选 × 数据集 × 轮次”比较中，同时满足速度和全部精度条件的组合为 **0 个**。']
    bygroup=defaultdict(list)
    for group,ds,row in complete:bygroup[group,ds].append(row)
    for (group,ds),values in bygroup.items():
        lines+=['',f'<details><summary>{ds} · {suite_name(group)} · {len(values)} 个候选</summary>']
        table(lines,['候选','FPS ↑','相对单段速度','ΔATE m','Δ平移 RPE m','Δ旋转 RPE °','ΔF1 百分点','同时胜出片段'],values)
        lines+=['','</details>']
    return lines,dict(winners=winners,count=count_candidates,groups=counts)

def probe_results(out,verify):
    grouped=[]
    for native_meta in sorted((out/'probes').rglob('native/meta.json')):
        ref=native_meta.parent;folder=ref.parent;m=read(native_meta);ds=ds_name(m['sequence']);scene=m['sequence']
        if m['resolution']!=[512,288]:continue
        vals={}
        for q in sorted(folder.glob('*/quality.json')):
            pol=q.parent.name;v=read(q);qm=read(q.parent/'meta.json')
            if not pairs_ref(qm,m,True):raise ValueError(f'Probe schedule mismatch at {q}')
            if pol!='native':
                flags=per_pair(q.parent,ref,True)
                verify.append(('教师干预',ds,m['schedule'],pol,scene,flags))
            if v['sequence']!=scene or v['frames']!=m['frames'] or v['policy']!=pol:raise ValueError(f'Probe score mismatch at {q}')
            vals[pol]=(v['pose']['rpe_rotation_deg'],v['pose']['ate_m'],v.get('depth',{}).get('cloud_trajectory_sim3',{}).get('f1_05_percent'))
        if 'native' in vals and 'base' in vals:
            grouped.append((ds,shortscene(scene),m['frames'],m['raw_ids'][0],m['schedule'],vals))
    lines=['## 教师干预','', '普通帧先执行跳算，再由完整网络提供被跳过区段的真实输出。两段依次各自使用本分支的当前输入。这里的 RPE、ATE、F1 均与数据集真值比较。7Scenes F1@5cm 使用该分支整段轨迹的 Sim(3)，应在本节内作同片段比较。运行教师的耗时与部署测速分别记录。']
    keys=['native','base','special','all_patch','mean_patch','rolled_patch']
    anchors=[]
    for ds,s,n,i,sched,v in grouped:
        if 'all_patch' not in v:continue
        anchors.append([f'{ds} {s}',f'{i} 起 {n} 帧',sched,*[fmt(v[k][0]) if k in v else '—' for k in keys]])
    if anchors:
        table(lines,['序列','片段','复用段数','原版','复用','仅相机及寄存器','全部图像位置','全图平均修正','空间错位'],[[r[0],r[1],{'two':'双段','first':'单段'}.get(r[2],r[2]),*r[3:]] for r in anchors])
        lines+=['','表中为相邻帧旋转 RPE（°）；数值越小越好。']
    tiles=[];grids=[];com=[];interp=[];deltas=[];f1=[];itr=defaultdict(lambda:[0,0,0])
    for ds,s,n,i,sched,v in grouped:
        title=f'{ds} {s} · {i} 起 {n} 帧 · '+{'two':'双段','first':'单段'}.get(sched,sched)
        for token,frac in [('.125','1/8'),('.25','1/4')]:
            def vget(name,j=0):
                value=v.get(name+'@'+token)
                return None if value is None else value[j]
            def rand(prefix):return [v[k][0] for k in sorted(v) if k.startswith(prefix) and k[len(prefix):].split('@')[0].isdigit() and k.endswith('@'+token)]
            def describe_rand(values):return '—' if not values else f'{mean(values):.3f}（{len(values)} 种子）'
            tile=('uniform','change','residual');grid=('pgrid','pchange','presidual')
            for methods,tab,pre in [(tile,tiles,'random'),(grid,grids,'prandom')]:
                if not all(vget(k) is not None for k in methods) or not rand(pre):continue
                tab.append([title,frac,*[fmt(vget(k)) for k in methods],describe_rand(rand(pre))])
            common=['pgrid','pgrid.mean','pgrid.center','pgrid.spread']
            if all(k+'@'+token in v for k in common):
                com.append([title,frac,*[fmt(vget(k)) for k in common]])
            ordered=['pgrid','pgrid.cell','pgrid.bilinear','pgrid.shufflebilinear']
            if not all(k+'@'+token in v for k in ordered):continue
            interp.append([title,frac,*[fmt(vget(k)) for k in ordered]])
            paired=(('pgrid.cell','pgrid'),('pgrid.bilinear','pgrid.cell'),('pgrid.shufflebilinear','pgrid.bilinear'))
            def del_(a,b,j):
                x,y=vget(a,j),vget(b,j)
                return None if x is None or y is None else x-y
            for j,(a,b) in enumerate(paired):
                if j==2:
                    itr[ds][0]+=1
                    itr[ds][1]+=int(del_(a,b,0)>0)
                    itr[ds][2]+=int(del_('pgrid.bilinear','pgrid',0)<0)
            deltas.append([title,frac,*[signed(del_(a,b,0)) for a,b in paired],signed(del_(paired[-1][0],paired[-1][1],1))])
            if ds=='7Scenes':f1.append([title,frac,*[fmt(vget(k,2),2) for k in ordered],signed(del_(paired[-1][0],paired[-1][1],2),2)])
    for title,desc,values in [
        ('整块替换','在全图挑选完整的 2×2 小块。随机对照同样选整块。',tiles),
        ('分格选点','每个 2×2 或 2×4 网格恰选四分之一或八分之一，即各格选一个位置。随机对照在每格内抽样。',grids)]:
        if not values:continue
        lines+=['',f'**{title}。**{desc} 表中为旋转 RPE（°）。']
        table(lines,['片段','预算','均匀','按当前变化','按教师误差','随机均值'],values)
    if com:
        lines+=['','**共同偏移与局部偏差。** 在相同均匀采样点上，分别尝试全图加上采样点的平均修正、仅在采样点加上减去均值后的修正，以及全图加平均修正并恢复采样点真值。']
        table(lines,['片段','预算','仅改采样点 °','全图加均值 °','采样点去均值 °','全图均值＋恢复采样点 °'],com)
    lines+=['','**相同采样点的空间传播。** 选点、预算、当前输入和教师输出保持一致。依次比较只改采样点、将修正复制到同格、双线性插值、把系数相同的修正向量打乱位置再双线性插值。三种传播方式都将已采样点写回对应的真实输出。']
    if interp:
        table(lines,['片段','预算','仅采样点 °','整格 °','双线性 °','打乱后双线性 °'],interp)
        table(lines,['片段','预算','整格 − 仅点 Δ旋转 °','双线性 − 整格 Δ旋转 °','打乱 − 双线性 Δ旋转 °','打乱 − 双线性 ΔATE m'],deltas)
        if f1:table(lines,['7Scenes 片段','预算','仅采样点 F1 %','整格 F1 %','双线性 F1 %','打乱 F1 %','打乱 − 双线性 百分点'],f1)
        lines+=['','与打乱位置相比，正确位置双线性插值的旋转 RPE 更低的组合数为 '+ '，'.join(f'{ds} {y}/{n}' for ds,(n,y,_) in sorted(itr.items()))+'。与仅改采样点相比，把修正插值到周围位置使旋转 RPE 降低的组合数为 '+'，'.join(f'{ds} {z}/{n}' for ds,(n,_,z) in sorted(itr.items()))+'。同一片段的两种预算共享视频帧。']
    else:lines+=['','四种干预尚无可完整配对的结果。']
    return lines,len(grouped),len(interp)

def verify_text(checks):
    lines=['## 关键帧一致性','','按相同原始帧号，逐字节比较保存的 4×4 位姿矩阵及 7Scenes 关键帧的 36×64 深度采样。不同方法会重复比较同一关键帧。「通过数/比较数」统计每个方法、片段、轮次的整组数组；组内任一字节差异都判为未通过。']
    groups=defaultdict(list);mismatch=[]
    for path,ds,group,pol,scene,val in checks:
        groups[path,ds].append(val)
        if not val['pose'] or val['depth'] is False:
            mismatch.append((path,scene,group,label(pol),val['pose'],val['depth'],val['maxpose'],val['maxz']))
    vals=[]
    for (name,ds),g in sorted(groups.items()):
        d=[i for i in g if i['depth'] is not None]
        vals.append([name,ds,f"{sum(i['pose'] for i in g)}/{len(g)}",sum(i['n'] for i in g),
                     f"{sum(i['depth'] for i in d)}/{len(d)}" if d else '—',sum(i['d'] for i in d) if d else '—'])
    table(lines,['类型','数据集','位姿逐位一致','位姿帧次','深度逐位一致','采样深度帧次'],vals)
    if mismatch:
        lines+=['','有差异的配对已列出最大绝对差。']
        table(lines,['类型','序列','组别','方法','位姿最大差','采样深度最大差'],[[p,s,g,a,f'{dx:.3g}' if dx is not None else '—',f'{dz:.3g}' if dz is not None else '—'] for p,s,g,a,_,__,dx,dz in mismatch])
    return lines

def outside(out):
    lines=['## 外部场景的特征检验与相关工作','', '校准使用 ARKitScenes、Waymo、TartanAir 的 122 个片段。结果取独立的 22 个场景、28 段，共 336 个普通帧样本。每帧存有 16 个空间位置。这里在单个区段上测教师特征平方误差，单位和下游轨迹、点云各异。']
    paths=[out/'cpu_innovation/summary.json',out/'cpu_local/summary.json']
    if all(p.exists() for p in paths):
        off,reg=map(read,paths)
        def err(start,which):
            return next(t['macro_fraction']*100 for t in off['scores'] if t['start']==start and t['selected_by']==which and t['budget']==4)
        def gain(start,which):
            return next(t['macro_relative_MSE_removed']*100 for t in reg['rows'] if t['start']==start and t['feature']==which and t['rank']==32 and t['selector']=='all')
        tab=[]
        for s,e in [(5,10),(12,16),(18,22)]:
            tab.append([f'{s}–{e}','25.0%',f"{err(s,'motion'):.1f}%",f"{err(s,'oracle_error'):.1f}%",f"{gain(s,'already_read'):.2f}%",f"{gain(s,'unread'):.2f}%"])
        table(lines,['层组','随机修复四点','变化最大四点','误差最大四点','补读已有通道','补读新通道'],tab)
        lines+=['','前三列是精确修复四个选中位置可消除的误差份额。后两列是给全部位置添加相同秩、相同宽度的小映射后消除的误差份额。']
    lines+=['','视频 Transformer 已有按时间变化筛选重算 token 的方法。[Eventful Transformers，ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Dutson_Eventful_Transformers_Leveraging_Temporal_Redundancy_in_Vision_Transformers_ICCV_2023_paper.pdf)',
            'FastVGGT 已使用分区随机采样保障空间覆盖。RegimeVGGT 已研究不同深度的几何作用及跨视图注意力对位姿的影响。论文创新判断要进一步验证相邻帧复用产生的误差如何传播，以及能否在真实计算时修正。[FastVGGT，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9f5b159f2c1d216d73bc0c289763dbfc-Abstract-Conference.html) · [RegimeVGGT，NeurIPS 2026](https://arxiv.org/abs/2606.18439)']
    return lines

def state(out,filename):
    data=read(out/filename) if (out/filename).exists() else {}
    return data.get('phase','待启动')
def render(out):
    from analysis_temporal_findings import csv_rows, rollout_section, temporal_section
    verify=[]
    real,stats=real_results(out,verify)
    probe,nprobes,interps=probe_results(out,verify)
    live=csv_rows(out/'metrics.csv')
    lines=['# LingBot-Map v2 原生分辨率复用实验','',*temporal_section(out,live),'',
           '## 当前证据','',
           f'在完成评分的 {nprobes} 个教师干预片段中，已有 {interps} 组相同网格点、相同预算的完整传播对照。所有真实测速均逐帧保留位姿和深度输出。']
    if stats:
        summary=[]
        for suite,zh in [('dev','开发'),('transfer','跨场景验证'),('test','独立确认')]:
            total=sum(v for (g,_),v in stats['groups'].items() if g.startswith(suite+'_'))
            wins=sum(g.startswith(suite+'_') for g,_,_ in stats['winners'])
            summary.append(f'{zh} {wins}/{total}' if total else zh+'待测')
        lines+=['','与单段复用相比，速度和全部适用精度指标同时胜出的候选及数据集组合数为'+'，'.join(summary)+'。各轮单独统计。']
    lines+=['',*real,'',*rollout_section(out,live),'',*probe,'',*verify_text(verify),'',*outside(out),'','## 待验证','']
    phases=[state(out,x) for x in SYNC_NAMES]
    zh={'running':'运行中','diagnostic':'教师干预中','finished':'已完成','finished_with_errors':'已结束，部分任务失败','error':'中断','waiting_for_gpu_lock':'等待显卡'}
    lines.append(f'空间重算队列{zh.get(phases[0],phases[0])}，通道补偿队列{zh.get(phases[1],phases[1])}。上表只纳入同片段、同设置且已评分的数据。')
    freezes=[('development_selection.json','空间重算'),('lightweight_selection.json','通道补偿'),('rollout_selection.json','误差传播校正')]
    for path,name in freezes:
        p=out/path
        if p.is_file():
            val=read(p);chosen=val.get('selected',val.get('schedule',val.get('policy')))
            if isinstance(chosen,list):chosen='、'.join(label(i['policy']) if isinstance(i,dict) and 'policy' in i else str(i) for i in chosen)
            if chosen:lines+=['',f'{name}按开发集冻结的配置为 {chosen}。']
    lines+=['','完整逐片段数据见 [真实推理指标](metrics.csv)，按方法的运行记录见 [实验汇总](results.md)。']
    data='\n'.join(lines)+'\n';dest=out/'findings.md'
    if not dest.exists() or dest.read_text()!=data:
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile('w',dir=out,encoding='utf8',delete=False) as f:f.write(data)
        Path(f.name).replace(dest)

def fingerprint(out):
    # Scores and selections are written last by their producers. Check statuses only
    # by phase so per-job progress updates do not invalidate the report.
    targets=[out/n for n in ('metrics.csv','temporal_mask/results.csv','rollout/audit.json','development_selection.json','lightweight_selection.json','rollout_selection.json','cpu_innovation/summary.json','cpu_local/summary.json')]
    targets.extend((out/'probes').rglob('quality.json'))
    return (tuple((str(p),stamp(p)) for p in sorted(targets)),tuple(state(out,n) for n in SYNC_NAMES))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=OUT);parser.add_argument('--watch',action='store_true')
    parser.add_argument('--interval',type=int,default=30)
    args=parser.parse_args()
    marker=None
    while True:
        try:
            new=fingerprint(args.root)
            if new!=marker:
                render(args.root);marker=new
            if not args.watch or all(s in TERMINAL for s in new[1]):break
        except (OSError,ValueError) as exc:
            if not args.watch:raise
            print('Waiting for complete paired inputs:',exc,flush=True)
        time.sleep(max(5,args.interval))
if __name__=='__main__':main()
