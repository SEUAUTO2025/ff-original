"""Audit realized singleton imbalance in the secondary matched-layout contrast."""
from statistics import mean
import json
from select_layouts import OUT,DEVELOP,CONFIRM,read_tables,scene_risk,signed_deltas
from assess_pairs import write_csv

def main():
    cfg=json.loads((OUT/'matched_freeze.json').read_text())
    high,low=[tuple(cfg[name]['blocks']) for name in ('high_predicted','low_predicted')]
    rows=[]
    for split,scenes in [('dev',DEVELOP),('confirm',CONFIRM)]:
        table=read_tables(OUT,scenes,{'native','single','multi'})
        for s in scenes:
            row=dict(split=split,scene=s)
            signed={}
            for role,blocks in [('high',high),('low',low)]:
                composite=scene_risk(table,s,blocks)
                additive=sum(scene_risk(table,s,(i,)) for i in blocks)
                row[role+'_composite']=composite;row[role+'_additive']=additive
                row[role+'_residual']=composite-additive
                signed[role]=signed_deltas(table,s,blocks)
                for i in blocks:
                    base=signed_deltas(table,s,(i,))
                    signed[role]={metric:val-base[metric] for metric,val in signed[role].items()}
            for field in ('composite','additive','residual'):
                row['gap_'+field]=row['high_'+field]-row['low_'+field]
            for metric in signed['high']:
                row['signed_residual_gap_'+metric]=signed['high'][metric]-signed['low'][metric]
            rows.append(row)
    write_csv(OUT/'matched_residuals.csv',rows)
    lines=['# 近同单删分数的两套布局：确认组再分解','',
       f'H = {high}，L = {low}。H 和 L 按开发组的近似单删总分匹配，冻结后在新场景直接运行。下表差值始终为 H 减 L，正值说明 H 更差。扣除后的剩余差只是共同标量风险的描述性非加性。','',
       '| 分组/片段 | 实际 H | 实际 L | 实际差 | 单删和 H | 单删和 L | 单删和差 | 实际差−单删和差 |',
       '|---|---:|---:|---:|---:|---:|---:|---:|']
    keys=('high_composite','low_composite','gap_composite','high_additive','low_additive','gap_additive','gap_residual')
    for split in ('dev','confirm'):
        chosen=[r for r in rows if r['split']==split]
        for r in chosen:
            lines.append('| '+r['scene']+' | '+' | '.join(f"{r[k]:.3f}" for k in keys)+' |')
        av={k:mean(r[k] for r in chosen) for k in keys}
        lines.append('| '+split+' 平均 | '+' | '.join(f"{av[k]:.3f}" for k in keys)+' |')
    hold=[r for r in rows if r['split']=='confirm']
    c,a,r=(mean(row['gap_'+field] for row in hold) for field in ('composite','additive','residual'))
    count=sum(row['gap_residual']>0 for row in hold)
    lines+=['',f'确认组 6 段原始组合差为 {c:.3f}，在同 6 段重算的单删总分差已为 {a:.3f}。把这部分减去后，剩余差 {r:+.3f}，{count}/6 段同向。开发组的单删近匹配条件没有自动迁移。此结果可以验证被冻结的 H/L 在确认段的实际排序，不能把全部布局差归因于交互。', '',
            '风险先对每一指标的单段平均恶化截取正部，所以剩余差同时包含模型交互、误差函数曲率和截断。逐指标移除正部计算的有符号剩余差见 CSV。对应确认段的单删仅用于事后归因，未用于选布局。']
    (OUT/'matched_residuals.md').write_text('\n'.join(lines)+'\n')
    print(c,a,r,count)

if __name__=='__main__':
    main()
