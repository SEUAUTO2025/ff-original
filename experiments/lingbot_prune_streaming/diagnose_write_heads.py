"""CPU-only scene- and domain-held-out diagnostics of every learned value correction."""
import argparse
import csv
import io
import json
from collections import defaultdict
import torch
from fit_write_maps import OUT, STAGES, freeze, statistics, solve, save_json


def eval_heads(stat, maps):
    out={}
    for j,s in enumerate(STAGES):
        w=maps[s]['delta'].double()
        b=maps[s]['bias'].double()-(maps[s]['center'].double().unsqueeze(-2)@w).squeeze(-2)
        pred2=(w*(stat['xx'][j]@w)).sum((-2,-1))+2*((stat['x'][j].unsqueeze(-2)@w).squeeze(-2)*b).sum(-1)+stat['count']*b.square().sum(-1)
        dot=(w*stat['xd'][j]).sum((-2,-1))+(b*stat['d'][j]).sum(-1)
        old=stat['energy'][j]
        e=old+pred2-2*dot
        if (old<=0).any() or (e<0).any() or (pred2<=0).any():raise ValueError('invalid head energy')
        alpha=(dot/pred2).clamp(0,1)
        oracle=(old+alpha.square()*pred2-2*alpha*dot)/old
        out[s]=dict(ratio=(e/old).tolist(),old=old.tolist(),err=e.tolist(),
                    oracle_gain=alpha.tolist(),oracle_ratio=oracle.tolist())
    return out


def diagnose(budget):
    sources=freeze()
    regions={'special':slice(0,5),'patch':slice(5,None)}
    moments=defaultdict(list)
    for i,rec in enumerate(sources):
        teacher,student=(torch.load(OUT/'samples'/f'{k}_{i}.pt',weights_only=True) for k in (0,budget))
        assert teacher['scene']==student['scene']==rec['scene']
        for reg,sl in regions.items():
            moments[reg].append(statistics(student['features'][:,:,sl],teacher['features'][:,:,sl]))
    raw=[]
    for split in ('one_scene','one_domain'):
        for reg,values in moments.items():
            for i,source in enumerate(sources):
                train=[j for j,r in enumerate(sources) if (j!=i if split=='one_scene' else r['dataset']!=source['dataset'])]
                assert len(train)==(5 if split=='one_scene' else 4)
                scores=eval_heads(values[i],solve([values[j] for j in train]))
                for stage,d in scores.items():
                    for h in range(len(d['ratio'])):
                        raw.append(dict(budget=budget,split=split,train_scenes=len(train),region=reg,
                                        domain=source['dataset'],scene=source['scene'],stage=stage,head=h,
                                        **{k:v[h] for k,v in d.items()}))
    domains=sorted({r['dataset'] for r in sources})
    def mean(vals):return sum(vals)/len(vals)
    stats=[];per=[]
    for split in ('one_scene','one_domain'):
        for reg in regions:
            for stage in STAGES:
                group=[r for r in raw if (split,reg,stage)==(r['split'],r['region'],r['stage'])]
                heads=[]
                for h in range(16):
                    rows=[r for r in group if r['head']==h]
                    assert len(rows)==6
                    domain_ratios={domain:mean([r['ratio'] for r in rows if r['domain']==domain]) for domain in domains}
                    k=sum(r['ratio']<1 for r in rows)
                    item=dict(split=split,region=reg,stage=stage,head=h,scene_wins=k,
                              stable=all(v<1 for v in domain_ratios.values()) and k>=4,
                              all_six=(k==6),domain_means=domain_ratios,mean_scene_ratio=mean([r['ratio'] for r in rows]),
                              pooled_ratio=sum(r['err'] for r in rows)/sum(r['old'] for r in rows))
                    heads.append(item);per.append(item)
                # Combine heads within scene with their true baseline SSEs before averaging six scenes.
                by_scene=[]
                for s in sources:
                    rs=[r for r in group if r['scene']==s['scene']]
                    by_scene.append(sum(r['err'] for r in rs)/sum(r['old'] for r in rs))
                stats.append(dict(split=split,region=reg,stage=stage,
                                  stable_heads=[r['head'] for r in heads if r['stable']],
                                  six_winning_heads=[r['head'] for r in heads if r['all_six']],
                                  mean_scene_ratio=mean(by_scene),
                                  pooled_ratio=sum(r['err'] for r in group)/sum(r['old'] for r in group),
                                  scene_wins=sum(v<1 for v in by_scene),
                                  domain_means={domain:mean([v for s,v in zip(sources,by_scene) if s['dataset']==domain]) for domain in domains}))
    out=dict(budget=budget,scenes=len(sources),domains=domains,stable_head_definition='Mean scene V error ratio < 1 in every domain and at least 4/6 strictly better scenes; six independent scenes from three calibration domains, 16 temporally correlated target commits per scene. Descriptive screen, not deployment selection or held-out geometry.',
             heldout_oracle='For diagnosis only, fit a scalar [0,1] on the evaluated scene to shrink the trained correction. Uses the held-out teacher values to set the scalar; never enters any tested method.',
             statistics=stats, per_head=per)
    save_json(OUT/f'b{budget}_heads.json',out)
    f=io.StringIO()
    w=csv.DictWriter(f,list(raw[0]));w.writeheader();w.writerows(raw)
    tmp=OUT/f'b{budget}_heads.csv.tmp'
    tmp.write_text(f.getvalue());tmp.replace(OUT/f'b{budget}_heads.csv')
    lines=[f'# 删 {budget} 块后各注意力头的历史 V 校准','',
           '6 个校准场景，Waymo、ARKitScenes、TartanAir 各 2 个。每场取 16 个中后期实际提交帧。每层 16 个头，分别拟合特殊 token 和图像 patch 的值向量。下表是复现部署时固定强度的校正结果，每次留一场景用其余 5 个场景拟合；按域留出时仅用另外两个域的 4 个场景拟合。','',
           '误差比为改后相对未改的 V 平方误差，越低越好。场景等权先在每个场景内按基线误差能量合并头，然后对 6 个场景取平均；整池则直接合并所有误差能量。稳定头要求三个域内的场景平均误差都下降，且至少 4/6 场景下降。这个筛查共用同一批校准场景，头数仅为描述统计，不等于外部泛化证据。','',
           '| 划分 | token | stage（0 起算） | 场景等权误差比 | 整池误差比 | 三个域均改善的头 | 六场均改善的头 | 层级改善场数 |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in stats:
        lines.append(f"| {'留一场景' if r['split']=='one_scene' else '留一域'} | {r['region']} | {r['stage']} | {r['mean_scene_ratio']:.3f} | {r['pooled_ratio']:.3f} | {len(r['stable_heads'])}/16 | {len(r['six_winning_heads'])}/16 | {r['scene_wins']}/6 |")
    lines+=['',f'[逐场逐头误差与仅用于诊断的理想收缩量](b{budget}_heads.csv) · [逐头及域内汇总](b{budget}_heads.json)']
    dest=OUT/f'b{budget}_heads.md';tmp=dest.with_suffix('.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(dest)
    print('head diagnostics ready',budget,flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--budget',choices=(12,16),required=True,type=int)
    args=ap.parse_args()
    torch.set_num_threads(2)
    diagnose(args.budget)

if __name__=='__main__':main()
