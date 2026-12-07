"""Frozen secondary test: can singleton geometric outputs select a combination without double runs?"""
import argparse
import csv
import itertools
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.spatial.transform import Rotation

from score_interactions import OUT,PREV,Scene,csv_atomic,geo
from select_layouts import DEVELOP,CONFIRM,persisted,scales,scene_risk,read_tables


def freeze():
    pool_src=json.loads((OUT/'pair_selection.json').read_text())
    pool=pool_src['pool']
    layouts=[]
    for keep in (2,4):
        for odd in itertools.combinations([b for b in pool if b%2],keep):
            for even in itertools.combinations([b for b in pool if not b%2],keep):
                layouts.append(tuple(sorted(odd+even)))
    assert len(layouts)==125
    by_scene={}
    for name in DEVELOP:
        group=OUT/'runs/single'/name
        old=PREV/name
        ids=None; v={}
        for b in pool:
            with np.load(group/f'b{b:02d}.npz') as z:
                if ids is None:
                    ids=z['ids'];ctx=Scene(name,ids)
                    assert ctx.split=='dev'
                    archive=json.loads((old/'meta.json').read_text())
                    idx=np.searchsorted(archive['raw_ids'],ids)
                    p0=geo.proper(np.load(old/'poses.npy')[idx])
                    r0=Rotation.from_matrix(p0[:,:3,:3])
                    dep0=getattr(ctx,'native_z',None)
                    K0=getattr(ctx,'native_K',None)
                assert np.array_equal(ids,z['ids'])
                p=geo.proper(z['poses'])
                fields=[(r0.inv()*Rotation.from_matrix(p[:,:3,:3])).as_rotvec(),p[:,:3,3]-p0[:,:3,3]]
                if dep0 is not None:
                    fields += [np.log(z['depth'].astype(float)/dep0),z['intrinsics'].astype(float)-K0]
                v[b]=fields
        risks={}
        for layout in layouts:
            sums=[sum(v[b][i] for b in layout) for i in range(len(v[pool[0]]))]
            p=p0.copy();p[:,:3,:3]=(r0*Rotation.from_rotvec(sums[0])).as_matrix()
            p[:,:3,3]+=sums[1]
            if dep0 is None: vals=ctx.score(p)
            else:
                dep=dep0*np.exp(sums[2]); K=K0+sums[3]
                assert np.isfinite(dep).all() and np.isfinite(K).all() and np.all(np.linalg.det(K)>0)
                vals=ctx.score(p,dep,K)
            risks[layout]=mean(max(0.,float(np.mean(vals[k]-ctx.native[k]))/tol) for k,tol in scales(name).items())
        by_scene[name]=risks
    scores={l:mean(by_scene[s][l] for s in DEVELOP) for l in layouts}
    picked={str(n):min((l for l in layouts if len(l)==n),key=lambda l:(scores[l],l)) for n in (4,8)}
    full=[dict(budget=len(l),blocks=list(l),predicted_risk=scores[l],by_scene={s:by_scene[s][l] for s in DEVELOP}) for l in sorted(layouts,key=lambda v:(len(v),scores[v],v))]
    data=dict(pool=pool,dev_only_single_sha256=pool_src['dev_only_sha256'],selected=picked,ranked=full)
    persisted(OUT/'directional_freeze.json',data,True)
    persisted(OUT/'directional_layouts.json',list(picked.values()),True)
    print('directional:',picked,flush=True)


def report():
    f=json.loads((OUT/'directional_freeze.json').read_text())
    s=json.loads((OUT/'pair_selection.json').read_text())
    baseline={n:tuple(sorted(s['ranks'][0][:n//2]+s['ranks'][1][:n//2])) for n in (4,8)}
    rows=[]
    for split,scenes in [('dev',DEVELOP),('confirm',CONFIRM)]:
        tbl=read_tables(OUT,scenes,{'native','multi'})
        for name in scenes:
            for n in (4,8):
                t=tuple(f['selected'][str(n)]); b=baseline[n]
                if t not in tbl[name] or b not in tbl[name]: continue
                g,ng=scene_risk(tbl,name,t),scene_risk(tbl,name,b)
                pair=dict(split=split,scene=name,budget=n,directional=json.dumps(t),baseline=json.dumps(b),risk_directional=g,risk_baseline=ng,delta=g-ng)
                for k in scales(name):
                    pair[k+'_directional']=float(tbl[name][t][k]);pair[k+'_baseline']=float(tbl[name][b][k])
                rows.append(pair)
    if not rows: return
    csv_atomic(OUT/'directional_check.csv',rows)
    words=['# 只由单删输出合成的几何布局','',
           '开发阶段用单删姿态、深度和内参的合成输出预测125种等配额布局。确认用实际多删前向。风险尺度及场景清单见 selection_protocol.md；此附加实验没有单独测速。','',
           '| 分组 | 删块数 | 实际配对片段数 | 单层排名风险 | 单删方向合成风险 | 后者风险更低 |','|---|---:|---:|---:|---:|---:|']
    for split in ('dev','confirm'):
        for n in (4,8):
            r=[x for x in rows if x['split']==split and x['budget']==n]
            if r:words.append(f"| {split} | {n} | {len(r)} | {mean(x['risk_baseline'] for x in r):.4f} | {mean(x['risk_directional'] for x in r):.4f} | {sum(x['delta']<0 for x in r)}/{len(r)} |")
    words+=['','| 确认数据集 | 删数 | 片段数 | 单层排名风险 | 单删方向合成风险 | 后者风险更低 |','|---|---:|---:|---:|---:|---:|']
    for dataset in ('7scenes','kitti','vbr'):
        for n in (4,8):
            r=[x for x in rows if x['split']=='confirm' and x['scene'].split('/')[0]==dataset and x['budget']==n]
            if r:
                words.append(f"| {dataset} | {n} | {len(r)} | {mean(x['risk_baseline'] for x in r):.4f} | {mean(x['risk_directional'] for x in r):.4f} | {sum(x['delta']<0 for x in r)}/{len(r)} |")
    words+=['','| 分组 | 片段 | 删数 | 单层排名风险 | 单删方向合成风险 |','|---|---|---:|---:|---:|']
    for r in rows:
        words.append(f"| {r['split']} | {r['scene']} | {r['budget']} | {r['risk_baseline']:.4f} | {r['risk_directional']:.4f} |")
    (OUT/'directional_check.md').write_text('\n'.join(words)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('freeze','report'));a=p.parse_args()
    (freeze if a.mode=='freeze' else report)()
