import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from shared import OUT,save
from point_control import CASES
def read(path):
    with path.open() as f:rs=list(csv.DictReader(f))
    for r in rs:
        for k in set(r)-{'scene','arm','actual'}:r[k]=float(r[k])
    return rs
def summary(threads):
    d=read(OUT/f'point_control_t{threads}.csv');rows=[]
    for seq,_ in CASES:
        for group in ['all','1','2+']:
            for support in ('id','cell'):
                r=[x for x in d if x['scene']==seq and (group=='all' or (group=='1')==(x['age']==1))]
                a=[x for x in r if x['arm']=='direct_'+support];b=[x for x in r if x['arm']=='relay_'+support];cf=[x for x in r if x['arm']=='direct_full']
                if not a:continue
                ar=lambda g,k:np.array([x[k] for x in g]);mean=lambda g,k:float(ar(g,k).mean())
                assert np.array_equal(ar(a,'points'),ar(b,'points')) and np.array_equal(ar(a,'frame'),ar(b,'frame'))
                if group=='1':
                    for k in ['accepted','pnp','matches','inliers','rot','tr']:
                        np.testing.assert_allclose(ar(a,k),ar(b,k),equal_nan=True,rtol=0,atol=1.e-9)
                common=(ar(a,'accepted')>0)&(ar(b,'accepted')>0)
                rms=lambda g,k:np.sqrt(np.mean(ar(g,k)[common]**2)) if common.any() else np.nan
                full=mean(cf,'wall_ms');direct=mean(a,'wall_ms');relay=mean(b,'wall_ms')
                grouped=defaultdict(list)
                for x,y in zip(a,b):grouped[x['anchor']].append([x['wall_ms'],y['wall_ms']])
                z=np.stack([np.sum(t,axis=0) for t in grouped.values()]);rng=np.random.default_rng(36192)
                bs=z[rng.integers(0,len(z),(2000,len(z)))].sum(1);lo,hi=np.percentile(bs[:,1]/bs[:,0],[2.5,97.5])
                row=dict(scene=seq,group=group,support=support,n=len(a),mean_age=mean(a,'age'),points=mean(a,'points'),fullpoints=mean(cf,'points'),full_ms=full,
                    d_ms=direct,r_ms=relay,ratio=relay/direct,lo=lo,hi=hi,d_lk=mean(a,'lk_ms'),r_lk=mean(b,'lk_ms'),d_pnp=mean(a,'pnp_ms'),r_pnp=mean(b,'pnp_ms'),
                    d_cpu=mean(a,'cpu_ms'),r_cpu=mean(b,'cpu_ms'),d_pnp_ok=mean(a,'pnp'),r_pnp_ok=mean(b,'pnp'),d_accept=mean(a,'accepted'),r_accept=mean(b,'accepted'),common=int(common.sum()),
                    d_tr=rms(a,'tr'),r_tr=rms(b,'tr'),d_rot=rms(a,'rot'),r_rot=rms(b,'rot'),count_fraction=(full-direct)/(full-relay) if abs(full-relay)>.05 else np.nan)
                rows.append(row)
    save(OUT/f'point_summary_t{threads}.csv',rows)
    decision={}
    for support in ('id','cell'):
        rr=[x for x in rows if x['group']=='all' and x['support']==support]
        g=lambda x:float(np.exp(np.mean(np.log(x))))
        geo=g([x['ratio'] for x in rr]);delta=float(np.mean([x['r_accept']-x['d_accept'] for x in rr]));rot=g([x['r_rot']/x['d_rot'] for x in rr]);tr=g([x['r_tr']/x['d_tr'] for x in rr])
        dom={}
        for d in ['kitti','vbr','7scenes']:
            z=[x for x in rr if x['scene'].startswith(d+'/')];dom[d]=dict(ratio=g([x['ratio'] for x in z]),accept=float(np.mean([x['r_accept']-x['d_accept'] for x in z])))
        passes=bool(geo<=.90 and max(x['ratio'] for x in dom.values())<=.95 and sum(x['ratio']<1 for x in rr)>=3 and delta>=-.02 and min(x['accept'] for x in dom.values())>=-.05 and max(rot,tr)<=1.05)
        decision[support]=dict(geo_cost=geo,delta_accept=delta,gtr_rot_ratio=rot,gtr_trans_ratio=tr,domain=dom,passed=passes)
    decision['pass_all']=all(decision[k]['passed'] for k in ['id','cell'])
    (OUT/f'point_result_t{threads}.json').write_text(json.dumps(decision,indent=2));return rows,decision
def main():
    p=argparse.ArgumentParser();p.add_argument('threads',type=int);args=p.parse_args();rows,deci=summary(args.threads)
    print(json.dumps(deci))
    tx=['# 相同三维角点数下，二维接力会更快吗？','',
    '每个普通帧两种算法使用完全相同的三维角点 ID。直接法用原始参考图模板，接力法用同一个角点在上一帧的位置。两者使用相同的当前图、内参、深度、21×21 LK 窗口、3 层金字塔、迭代终止条件、RANSAC 参数和覆盖门槛。同时测原始参考使用全量角点的情况，以拆分点数变少与模板变近的贡献。记录实际普通帧匹配调用，不含共同的输入解码、深度投影或神经参考建立。','',
    '严格分布对照只保留在原锚图和上一帧位于同一个 4×3 网格单元的原始点，并对每格限 16 点。两边每个格子的点数完全一致，原始物理三维点也完全一致。第 1 帧的两个模板、图像和点相同，用作负对照；所有第 1 帧的匹配数、内点、接受决定和 GT 误差都逐项核对相同。每条视频取 26 个真实参考片段，每个调用交替顺序重复两次。KITTI 10 用已存的 Age4 路由，其余 5 个视频用 Age8。','',
    f'OpenCV 线程数为 {args.threads}。下方耗时是 CPU 匹配实际用时。每个速度比都先在单个视频内计算，再对六个视频取几何平均。GT 为相同接受事件上的锚到当前相对平移/旋转误差，米的转换使用该轨迹共同尺度。','',
    '|同源点 ID 对照|普通帧|全量→相同点数|原全量直接法 ms|等点数直接→接力 ms|等点数 LK ms|等点数 PnP ms|总耗时比 [锚级 95% 区间]|接受率直接→接力|共同 GT 平移 m / 旋转°，直接→接力|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['group']!='all' or r['support']!='id':continue
        tx+=['|{}|{}|{:.0f}→{:.0f}|{:.2f}|{:.2f}→{:.2f}|{:.2f}→{:.2f}|{:.2f}→{:.2f}|{:.3f} [{:.3f}, {:.3f}]|{:.1%}→{:.1%}|{:.3f}→{:.3f} / {:.3f}→{:.3f}|'.format(r['scene'],r['n'],r['fullpoints'],r['points'],r['full_ms'],r['d_ms'],r['r_ms'],r['d_lk'],r['r_lk'],r['d_pnp'],r['r_pnp'],r['ratio'],r['lo'],r['hi'],r['d_accept'],r['r_accept'],r['d_tr'],r['r_tr'],r['d_rot'],r['r_rot'])]
    tx+=['','|留出视频|相同点数且相同空间分布，耗时比|模板相同的第 1 帧，耗时比|年龄至少 2、相同 ID 的耗时比|','|---|---:|---:|---:|']
    for sc,_ in CASES:
        q={(r['group'],r['support']):r for r in rows if r['scene']==sc}
        tx+=[f'|{sc}|{q["all","cell"]["ratio"]:.3f}|{q["1","id"]["ratio"]:.3f}|{q["2+","id"]["ratio"]:.3f}|']
    tx+=['','|匹配控制|总耗时比|接受率变化|共同 GT 平移 / 旋转误差比|','|---|---:|---:|---:|']
    for m in ('id','cell'):
        r=deci[m];tx+=[f'|{m}|{r["geo_cost"]:.3f}|{r["delta_accept"]:+.1%}|{r["gtr_trans_ratio"]:.3f} / {r["gtr_rot_ratio"]:.3f}|']
    tx+=['',f'预注册判定为 {deci["pass_all"]}。需要同源与严格空间控制的总耗时比都 ≤0.90，三个数据域分别 ≤0.95，同时保证接受率和 GT。完整逐帧测量与所有阈值保存在同目录。']
    (OUT/f'point_report_t{args.threads}.md').write_text('\n'.join(tx)+'\n')
if __name__=='__main__':main()
