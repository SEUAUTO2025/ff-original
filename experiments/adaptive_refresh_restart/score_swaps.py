"""Single-refresh interventions in exact real-anchor replay tables. No live controller here."""
import argparse
import csv
import json
import math
import sys
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'experiments/key4_refresh_value'))
from metrics import _alignment, rotation_rpe_deg, translation_rpe_m, summarize_pose

OUT = ROOT/'outputs/adaptive_refresh_restart'
OFFSETS = (0,-1,1,-2,2)
METRICS = ('ate_m','rpe_t_m','rpe_deg','depth_pct')


def save_rows(path, rows, default=('window',)):
    keys = list(rows[0]) if rows else list(default)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader();w.writerows(rows)
    tmp.replace(path)


@dataclass
class Route:
    actions: np.ndarray
    ages: np.ndarray
    pre_age: np.ndarray

    def counts(self):
        return dict(calls=int((self.ages==0).sum()),
                    failures=int((self.actions=='fallback').sum()),
                    active=int((self.actions=='active').sum()),
                    caps=int((self.actions=='cap').sum()))


class Bank:
    def __init__(self, file):
        self.name = file.stem
        with np.load(file,allow_pickle=False) as d:
            self.ids = d['ids'].copy()
            self.seq = str(d['seq']) if 'seq' in d else str(d['dataset'])+'/'+str(d['scene'])
            self.source_frames=int(d['source_frames'])
            self.commit=d['commit'].copy()
            self.gt=d['gt_pose'].astype(float)
            self.native=d['native_pose'].astype(float)
            self.ok=d['ok'].copy()
            self.attempted=d['attempted'].copy() if 'attempted' in d else None
            self.match=d['match_pose'].astype(float)
            self.dep=d['depth_rel'].astype(float)
        self.n=len(self.ids)
        self.idx=np.arange(self.n)
        self.valid=np.isfinite(self.gt).all(axis=(1,2))
        assert len(self.ids)>3 and np.all(np.diff(self.ids)==1)
        assert self.commit.shape==(self.n,) and self.match.shape==(*self.ok.shape,4,4)
        assert np.isfinite(self.native).all() and np.all(np.isfinite(self.match[self.ok[:,1:].nonzero()[0], self.ok[:,1:].nonzero()[1]+1]))
        assert self.ok.shape[1]>=11
        expected=(self.ids<8) | (((self.ids-8)%math.ceil(self.source_frames/320))==0)
        np.testing.assert_array_equal(self.commit,expected)
        if self.attempted is not None:
            assert self.commit[0]
            assert np.all(~self.ok[:,1:] | self.attempted[:,1:])

    def route(self,H,requests=None):
        """Scheduled requests always pay. Otherwise use deterministic ordinary-match acceptance."""
        actions=np.full(self.n,'match',dtype='<U10')
        ages=np.zeros(self.n,dtype=int);pre=ages.copy()
        actions[0]='start';a=0
        for i in range(1,self.n):
            g=i-a;pre[i]=g
            if self.commit[i]:
                act='commit'
            elif requests is not None and i in requests:
                act='active'
            elif g>=H:
                act='active' if requests is None else 'cap'
            else:
                if self.attempted is not None and not self.attempted[i,g]:
                    raise ValueError(f'{self.name}: missing realizable match {i},{g}')
                act='match' if self.ok[i,g] else 'fallback'
            actions[i]=act
            if act=='match':ages[i]=g
            else:a=i
        return Route(actions,ages,pre)

    def poses(self,r):
        p=self.native.copy();matched=r.ages>0
        p[matched]=self.match[self.idx[matched],r.ages[matched]]
        return p

    def fit_baseline(self,r):
        self.base_pose=self.poses(r)
        self.gauge=_alignment(self.base_pose,self.gt)
        self.base_frame=self.errors(r)
        z=summarize_pose(self.base_pose,self.gt,self.gauge[0],native_poses=self.base_pose)
        for k,v in zip(('ate_common_m','rpe_translation_m','rpe_rotation_deg'),self.means(self.base_frame)[:3]):
            np.testing.assert_allclose(z[k],v,rtol=1e-7,atol=1e-10)

    def errors(self,r):
        p=self.poses(r);s,rot,t=self.gauge
        arr=np.full((self.n,4),np.nan)
        arr[self.valid,0]=np.sum((s*p[self.valid,:3,3]@rot.T+t-self.gt[self.valid,:3,3])**2,axis=1)
        kk=np.flatnonzero(self.valid[1:]&self.valid[:-1])+1
        if len(kk):
            p0,p1,g0,g1=p[kk-1],p[kk],self.gt[kk-1],self.gt[kk]
            arr[kk,1]=translation_rpe_m(p0,p1,g0,g1,s)**2
            arr[kk,2]=rotation_rpe_deg(p0,p1,g0,g1)**2
        arr[:,3]=0
        match=r.ages>0
        arr[match,3]=100*self.dep[self.idx[match],r.ages[match]]
        assert np.all(np.isfinite(arr[:,3]))
        return arr

    @staticmethod
    def means(x):
        m=np.nanmean(x,axis=0);m[:3]=np.sqrt(m[:3]);return m

    def row(self,H,policy,route,changes):
        metrics=self.means(self.errors(route))
        return dict(window=self.name,seq=self.seq,H=H,policy=policy,changes=changes,
                    **route.counts(),**dict(zip(METRICS,metrics)))


@dataclass
class Choice:
    s:int
    t:int
    beg:int
    end:int
    gain:float
    strict:bool


def candidates(b,H,base):
    active=set(np.flatnonzero(base.actions=='active'));rows=[];choices=[]
    counters=Counter()
    native=base.ages==0
    # Deterministic baseline schedules plus the same hard upper age reproduce stock exactly.
    check=b.route(H+2,active)
    np.testing.assert_array_equal(check.actions,base.actions)
    for s in sorted(active):
        for diff in OFFSETS[1:]:
            t=s+diff;counters['tested']+=1
            if not 0<t<b.n or base.actions[t]!='match':counters['nonoptional_target']+=1;continue
            beg,last=sorted((s,t))
            if native[beg+1:last].any():counters['intervening_native']+=1;continue
            alt=b.route(H+2,(active-{s})|{t})
            # At both decision points the ordinary route must be viable before either candidate
            # chooses the genuine neural result, under its OWN reference and tracking history.
            if any(not b.ok[k,r.pre_age[k]] for k in (s,t) for r in (base,alt)):
                counters['pair_not_matchable']+=1;continue
            assert alt.actions[s]=='match' and alt.actions[t]=='active'
            common=np.flatnonzero(native & (alt.ages==0) & (b.idx>last))
            if not len(common):counters['right_censored']+=1;continue
            end=common[0]
            assert np.array_equal(alt.ages[:beg],base.ages[:beg]) and np.array_equal(alt.ages[end:],base.ages[end:])
            cf=b.errors(alt)
            if not b.valid[beg:end].any():counters['no_valid_gt']+=1;continue
            counts=alt.counts();bc=base.counts()
            assert counts['active']==bc['active']
            # Only the emission at or before end changes; the edge into end can still differ.
            sl=slice(beg,end+1)
            delta=np.nansum(b.base_frame[sl]-cf[sl],axis=0)
            gain=float(delta[0])
            frame_gain=b.base_frame[:,0]-cf[:,0]
            immediate=float(np.nansum(frame_gain[[s,t]]))
            between=float(np.nansum(frame_gain[beg+1:last]))
            following=float(np.nansum(frame_gain[last+1:end+1]))
            np.testing.assert_allclose(immediate+between+following,gain,rtol=1.e-9,atol=1.e-10)
            strict=counts['calls']==bc['calls'] and counts['failures']==bc['failures']
            choices.append(Choice(s,t,beg,end,gain,strict))
            locb=b.means(b.base_frame[sl]);loca=b.means(cf[sl])
            locb_dict={f'base_local_{k}':v for k,v in zip(METRICS,locb)}
            loca_dict={f'swap_local_{k}':v for k,v in zip(METRICS,loca)}
            rows.append(dict(window=b.name,seq=b.seq,H=H,slot_raw=int(b.ids[s]),target_raw=int(b.ids[t]),
                         offset=diff,start_raw=int(b.ids[beg]),rejoin_raw=int(b.ids[end]),strict_cost=int(strict),
                         full_diff=counts['calls']-bc['calls'],fail_diff=counts['failures']-bc['failures'],
                         saved_ate_sse_m2=gain,candidates_ate_sse_m2=immediate,between_ate_sse_m2=between,following_ate_sse_m2=following,window_ate_mse_reduction=gain/b.valid.sum(),**locb_dict,**loca_dict))
    return rows,choices,counters


def choose_nonoverlap(options):
    """Exact best gain over the finite library of pairwise, provably disjoint interventions."""
    ordered=sorted(options,key=lambda x:(x.end,x.beg,x.s,x.t))
    ends=[x.end for x in ordered];states=[(0.,[])]
    for op in ordered:
        prior=states[bisect_left(ends,op.beg)]
        proposal=(prior[0]+op.gain,prior[1]+[op])
        states.append(proposal if proposal[0]>states[-1][0]+1.e-12 else states[-1])
    return states[-1][1]


def constant(options,d):
    # Intentionally optimistic fixed-offset control: same retrospective feasibility filter as
    # the oracle, zero-offset baseline for inaccessible moves; overlap resolves chronologically.
    seq=sorted((x for x in options if x.t-x.s==d),key=lambda x:(x.s,x.t));keep=[]
    for x in seq:
        if not keep or x.beg>keep[-1].end:keep.append(x)
    return keep


def composed(b,H,base,ops):
    req=set(np.flatnonzero(base.actions=='active'))
    req.difference_update(x.s for x in ops);req.update(x.t for x in ops)
    r=b.route(H+2,req)
    actual=np.nansum(b.base_frame[:,0]-b.errors(r)[:,0])
    np.testing.assert_allclose(actual,sum(x.gain for x in ops),rtol=1.e-7,atol=1.e-9)
    if all(x.strict for x in ops):assert r.counts()==base.counts()
    return r


def eval_bank(b,H):
    base=b.route(H)
    b.fit_baseline(base)
    rows,opts,counts=candidates(b,H,base)
    strict=[op for op in opts if op.strict];summary=[b.row(H,'baseline',base,0)]
    for key,opt in [('same_requested',opts),('same_actual',strict)]:
        selected=choose_nonoverlap(opt)
        selected_ids={(int(b.ids[o.s]),int(b.ids[o.t])) for o in selected}
        for row in rows:row['selected_'+key]=int((row['slot_raw'],row['target_raw']) in selected_ids)
        summary.append(b.row(H,'best_nonoverlap_'+key,composed(b,H,base,selected),len(selected)))
    for d in OFFSETS:
        sel=constant(strict,d)
        summary.append(b.row(H,'fixed_offset_'+str(d),composed(b,H,base,sel),len(sel)))
        if d:
            summary.append(b.row(H,'causal_age_'+str(H+d),b.route(H+d),-1))
    times={o.s for o in opts};times_strict={o.s for o in strict}
    return rows,summary,dict(window=b.name,seq=b.seq,H=H,frames=b.n,source_frames=b.source_frames,
            stride=math.ceil(b.source_frames/320),commits_excluding_common_start=int(b.commit[1:].sum()),
            baseline_active=base.counts()['active'],baseline_failed=base.counts()['failures'],
            eligible_slots=len(times),strict_slots=len(times_strict),pair_choices=len(opts),
            strict_choices=len(strict),no_active=int(base.counts()['active']==0),
            **{k:counts[k] for k in ('tested','nonoptional_target','intervening_native','pair_not_matchable','right_censored','no_valid_gt')})


def read_bank(*args,**kwargs):
    return Bank(*args,**kwargs)


def grouped(rows):
    out={}
    for r in rows:out.setdefault((r['seq'],r['window'],r['H']),{})[r['policy']]=r
    return out


def best_constant(groups,scope,s,h):
    # Give each calibration sequence equal weight, then each of its windows equal weight.
    scores={d:{} for d in OFFSETS}
    for (scene,window,H),r in groups.items():
        if H!=h or scene==s or (scope=='dataset' and scene.split('/')[0]!=s.split('/')[0]):continue
        for d in OFFSETS:
            q=r['fixed_offset_'+str(d)]['ate_m']**2/max(r['baseline']['ate_m']**2,1.e-15)
            scores[d].setdefault(scene,[]).append(float(q))
    if not scores[0]:return 0,0
    payoff={d:np.mean([np.mean(x) for x in f.values()]) for d,f in scores.items()}
    return min(OFFSETS,key=lambda d:payoff[d]),len(scores[0])


def group_mean(rows,key):
    vals={}
    for r in rows:vals.setdefault(r['seq'],[]).append(float(r[key]))
    return np.mean([np.mean(v) for v in vals.values()])


def pooled(groups,h,subset,policy):
    buckets={}
    for (seq,win,H),mapping in groups.items():
        if H!=h or win not in subset:continue
        a,b=mapping['baseline'],mapping[policy]
        v=buckets.setdefault(seq,[])
        v.append([b[k]/max(a[k],1.e-12) for k in METRICS]+[b['calls']-a['calls']])
    if not buckets:return None
    return np.mean([np.mean(x,axis=0) for x in buckets.values()],axis=0)


def add_controls(table):
    groups=grouped(table);add=[];settings=[]
    for (seq,w,h),mapping in groups.items():
        for scope in ('global','dataset'):
            d,count=best_constant(groups,scope,seq,h)
            name=scope+'_offset_loso'
            result={**mapping['fixed_offset_'+str(d)],'policy':name}
            add.append(result)
            settings.append(dict(window=w,seq=seq,H=h,scope=scope,calibration_scenes=count,offset=d))
    table+=add
    return settings


def report(out,table,opps,events,bankname):
    groups=grouped(table)
    lines=['# 完整前向换个时机是否有价值','',
           f'数据为 {bankname}。主基线 A8，补充 A4。每个窗口首帧是共同的真实参考，原始提交计划保持不动。真值只用于离线评分。数值描述短窗口内的可移动机会，不能换算为实时 FPS。','',
           '每个自愿刷新与前后 1 或 2 个普通帧交换。两条真实分支在两个候选帧各自都须能匹配。其余基线主动名额保持固定，保留真实匹配回退，延期时允许参考年龄到 H+2。从两分支开始分歧一直评到下一次共同刷新；没有在窗口内重新合流的对照被单独计数。严格对照同时要求最终完整前向次数和失败匹配次数一致。','',
           'ATE 统一使用各窗口原基线拟合的 Sim(3)，RPE 平移使用同一尺度。深度是相对逐帧原生结果的 AbsRel，不是传感器误差。按窗口计算指标与基线的比值，窗口先在序列内等权，再按序列等权。','',
           '| 基线 | 窗口范围 | 窗口数 | 严格可移动名额/基线主动名额 | 等调用事后 ATE / 基线 | 等调用平移 RPE / 基线 | 等调用旋转 RPE / 基线 | 等调用深度偏差 / 基线 | 留一序列固定挪动 ATE / 基线 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for h in (8,4):
        source=[x for x in opps if x['H']==h]
        for label,sub in [('全量',source),('存在严格互换',[x for x in source if x['strict_slots']]),('没有严格互换',[x for x in source if not x['strict_slots']])]:
            names={r['window'] for r in sub};p=pooled(groups,h,names,'best_nonoverlap_same_actual');c=pooled(groups,h,names,'global_offset_loso')
            counts=f"{sum(x['strict_slots'] for x in sub)}/{sum(x['baseline_active'] for x in sub)}"
            fmt=[f'{v:.3f}' for v in [*p[:4],c[0]]] if p is not None else ['—']*5
            lines.append('| '+' | '.join([f'A{h}',label,str(len(sub)),counts,*fmt])+' |')
    lines+=['','在具有严格配对的窗口中，联合最优仅覆盖本次枚举的互不重叠局部修改。它用同窗真值事后选择，单优化共同坐标 ATE，平移/旋转 RPE 与深度按同一选择评估，不保证同时改善。每个组合都通过整条路线重放并严格核验调用数、失败数和误差加和。固定偏移对照将一个带符号偏移应用到所有可行名额，冲突时取较早事件；同时提供只用别的序列选偏移的全局/同域常量。固定偏移控制与事后最优共享可行性过滤，也不能原样上线。另列不使用未来的固定 Age 时钟，但其调用预算可能不同。','',
           '| 基线 | 存在严格互换的场景 | 仅因计划没有主动名额的窗口 | 有主动名额但无严格互换的窗口 |',
           '|---|---|---:|---:|']
    for h in (8,4):
        source=[x for x in opps if x['H']==h]
        scenes=', '.join(sorted({x['seq'] for x in source if x['strict_slots']})) or '无'
        lines.append(f"| A{h} | {scenes} | {sum(x['no_active'] for x in source)} | {sum(x['baseline_active']>0 and not x['strict_slots'] for x in source)} |")
    lines+=['','三个互斥时间段的归因使用基线减互换的 ATE 平方误差之和（m²）：两个候选帧本身，严格位于两个候选之间的帧，以及第二个候选之后到共同锚。每个事件的三项相加严格等于该互换的全部收益。最后一项描述输出三维参考改变后的后续效应，其有无都不能单独证明可预测性。不同来源视频具有不同尺度，不以跨域相加的 m² 作主结果。各域数值另存 attribution.csv。','',
           '[预定规则](protocol.md) · [全部窗口/未实现的机会](opportunities.csv) · [逐次互换与后续影响](swap_events.csv) · [逐域归因](attribution.csv) · [实际回退/各项误差](policies.csv) · [时间常量留一选择](time_controls.csv)']
    lines += ['', '## 分域机会与收益来源', '',
              '| 基线及域 | 可严格互换的名额 | 同主动名额最优 ATE 比 | 对应完整调用数差/窗 | 同最终成本最优 ATE 比 | 两候选 / 中间 / 后续的 ATE 平方和改善 m² |',
              '|---|---:|---:|---:|---:|---:|']
    for h in (8,4):
        for ds in ('kitti','7scenes','vbr'):
            sub=[r for r in opps if r['H']==h and r['seq'].split('/')[0]==ds]
            if not sub:continue
            names={r['window'] for r in sub}
            req=pooled(groups,h,names,'best_nonoverlap_same_requested')
            actual=pooled(groups,h,names,'best_nonoverlap_same_actual')
            applied=[r for r in events if r['H']==h and r['window'] in names and r['selected_same_actual']]
            parts=[sum(r[k] for r in applied) for k in ('candidates_ate_sse_m2','between_ate_sse_m2','following_ate_sse_m2')]
            values=' / '.join(f'{x:.6g}' for x in parts)
            lines.append(f"| A{h} {ds} | {sum(x['strict_slots'] for x in sub)} | {req[0]:.3f} | {req[4]:+.2f} | {actual[0]:.3f} | {values} |")
    (out/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--direct-sanity',action='store_true')
    a=arg.parse_args()
    if a.direct_sanity:
        paths=sorted((ROOT/'outputs/key4_refresh_value/pairs').glob('*.npz'))
        out=OUT/'sanity_direct';name='旧 direct 银行，仅用于评分实现核验，不代表接力'
    else:
        plan=json.loads((OUT/'banks/plan.json').read_text());paths=[OUT/'banks'/j['filename'] for j in plan['jobs']]
        assert (OUT/'banks/GPU_done').exists() and len(set(paths))==len(paths)
        out=OUT/'swaps';name='实际接力匹配银行'
    out.mkdir(parents=True,exist_ok=True)
    tab=[];ev=[];opp=[]
    for p in paths:
        b=Bank(p)
        for h in (8,4):
            events,rows,op=eval_bank(b,h)
            ev.extend(events);tab.extend(rows);opp.append(op)
    ctl=add_controls(tab)
    save_rows(out/'policies.csv',tab);save_rows(out/'swap_events.csv',ev)
    save_rows(out/'opportunities.csv',opp);save_rows(out/'time_controls.csv',ctl)
    attr=[]
    for w in opp:
        sample=[e for e in ev if e['window']==w['window'] and e['H']==w['H'] and e['selected_same_actual']]
        attr.append(dict(window=w['window'],seq=w['seq'],H=w['H'],applied=len(sample),
                         **{k:sum(r[k] for r in sample) for k in ('saved_ate_sse_m2','candidates_ate_sse_m2','between_ate_sse_m2','following_ate_sse_m2')}))
    save_rows(out/'attribution.csv',attr)
    report(out,tab,opp,ev,name)
    (out/'scoring_done').touch()
    print(name,'windows',len(paths),'comparisons',len(ev),'H8/H4 strict',*[sum(x['strict_choices'] for x in opp if x['H']==h) for h in (8,4)])


if __name__=='__main__':main()
