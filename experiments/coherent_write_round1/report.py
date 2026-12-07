from pathlib import Path
import csv,json, numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/write_value_round1/coherence'
def main():
    plan=json.loads((OUT/'precommit.json').read_text());by=[];records=[]
    for name in plan['sequences']:
        data=json.loads((OUT/(name.replace('/','-')+'.json')).read_text())
        for channel in ('depth','translation','rotation'):
            vals=[]
            for e in data:
                unit=e['metrics'][channel]
                records.append(dict(seq=name,first=e['first'],second=e['second'],horizon=e['horizon'],channel=channel,**{k:v for k,v in unit.items() if k!='raw'}))
                vals.append(unit)
            summed=lambda k:sum(x[k] for x in vals)
            by.append(dict(scene=name,metric=channel,coherent_split_ratio=summed('coherent')/max(summed('split'),1.e-12),interaction_over_joint=np.sqrt(sum(x['interaction_norm']**2 for x in vals)/max(sum(x['joint_change']**2 for x in vals),1.e-12)),raw_windows=len(data)//2))
    with (OUT/'events.csv').open('w') as f:
        w=csv.DictWriter(f,records[0]);w.writeheader();w.writerows(records)
    with (OUT/'by_scene.csv').open('w') as f:
        w=csv.DictWriter(f,by[0]);w.writeheader();w.writerows(by)
    rng=np.random.default_rng(4819)
    lines=['# 同一时刻的中层和深层历史是否需要一起保留','','在实际原生历史中选两次相邻写入。中层 8 组、深层 8 组各只保留其中一帧的真实空间页。两组同时取第一帧或同时取第二帧，得到同帧分配；一组取第一帧、另一组取第二帧，得到分帧分配。平均两种方向，使每层的页数、候选帧的年龄分布、注意力预算相同。所有浅层页、相机和特殊 token 始终是真值，未来帧照常经过真实网络，已输出结果保持因果。','','| 读出 | 同帧 / 分帧误差比 | 按场景重采样95%区间 | 同帧更好的场景 |','|---|---:|---:|---:|']
    for k in ('depth','translation','rotation'):
        r=np.array([d['coherent_split_ratio'] for d in by if d['metric']==k]);ratio=np.exp(np.mean(np.log(r)))
        ci=np.exp(np.quantile(np.mean(np.log(r[rng.integers(len(r),size=(10000,len(r)))]),axis=1),[.025,.975]))
        lines.append(f'| {k} | {ratio:.3f} | {ci[0]:.3f}–{ci[1]:.3f} | {(r<1).sum()}/{len(r)} |')
    lines+=['','## 单帧干预的有符号交互','','对第二个历史帧分别拿掉所有空间页、只保留中层、只保留深层、同时保留中深层。在逐像素对数深度、相机坐标平移、旋转向量上，直接计算“两组一起产生的变化”与“两个单组变化之和”的差异。以下是该差异的 RMS 与联合变化 RMS 之比，0 表示输出变化纯线性可加。','', '| 场景 | 深度 | 平移 | 旋转 |','|---|---:|---:|---:|']
    for s in plan['sequences']:
        ss=[x['interaction_over_joint'] for x in by if x['scene']==s];lines.append('| '+s+' | '+' | '.join(f'{x:.3f}' for x in ss)+' |')
    lines+=['','这里用原生读出作为反事实对照，各条件都先真正计算过两个写入。该实验只衡量固定页数的选择后果；部署速度、绝对 GT 精度需要另行验证。','', '[配对事件](events.csv) · [按场景汇总](by_scene.csv) · [预定方案](precommit.json)']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
