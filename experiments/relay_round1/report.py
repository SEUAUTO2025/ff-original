import csv,json
from pathlib import Path
import numpy as np
from shared import OUT
def read(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))
def f(r,k):return float(r[k])
def pct(x):return f'{100*x:.1f}%'
def safe(x):return '—' if not np.isfinite(x) else f'{x:.3f}'
def run():
    data=read('dev_summary.csv')+read('held_summary.csv')
    readouts={s:json.loads((OUT/(s+'.json')).read_text()) for s in ('dev','held')}
    rr=read('recorded02.csv');digital=json.loads((OUT/'recorded02_candidate.json').read_text());decision=json.loads((OUT/'decision.json').read_text())
    m=decision['selected'];actual=lambda label:[r for r in rr if r['actual']==label]
    dev=[r for r in data if r['scene']=='kitti/02']
    rows=['# 更新二维对应，固定三维参考','','**KITTI 02 上，接力跟踪能明显减少 PnP 失败，但跨场景的长时间存活提升不足。** 取同一个真实网络参考，角点、三维坐标、深度、内参和位姿均固定。每帧接力只更新图像中的二维位置。原始输入为 512×288，KITTI 02 的记录包含 768 帧。','',
    '## 已发生的 KITTI 02 回退','','真实评测中，年龄上限从 4 改到 8 后，整条片段的回退为 11→107，FPS 为 61.29→61.19。这里用 Age8 的真实参考时间线重新匹配，去掉前 32 帧后剩余 580 次成功、104 次回退。用档案 36×64 深度求 PnP，再做 72×128 的点投影覆盖检查，结果如下。','',
    '|原始记录|重放 PnP 失败|PnP 成功、覆盖低于 0.8|重放通过|','|---|---:|---:|---:|']
    for label in ['match','fallback']:
        sr=actual(label);failed=sum(f(r,'pnp')==0 for r in sr);cv=sum(f(r,'pnp')>0 and f(r,'coverage72')<.8 for r in sr)
        rows+= [f'|{label}（{len(sr)}）|{failed}|{cv}|{len(sr)-failed-cv}|']
    full=digital['all_actual_events'];checked=digital['where_baseline_reproduced']
    rows += ['',f'接力在固定原始日程下恢复 {full["recover"]}/{len(actual("fallback"))} 次实际回退，损失 {full["loss"]}/{len(actual("match"))} 次原成功。仅统计直接法与原始路由判断一致的 {checked["n"]} 对，恢复 {checked["recover"]}、损失 {checked["loss"]}。这些帧的 CPU LK＋PnP 均值 {checked["direct_ms"]:.2f}→{checked["candidate_ms"]:.2f} ms。恢复一次回退会改变下一帧实际使用的参考，因此这组数不能换算成整段实际 FPS。','',
    '## 共享参考窗口','','从 Age4 的付费读出中抽取相隔至少 13 帧的参考，每个参考展开 12 个连续原始帧。所有方法共用 RANSAC PnP、内点、图像尺寸与 0.8 覆盖门槛。单帧接受可在此前失败后重新计算；连续存活则要求从第 1 帧至表中年龄每一帧都通过。原版四邻点投影在 72×128 网格近似，36×64 网格作敏感性检查。图像解码、首次角点检测和投影计算均不计入 LK＋PnP 时间。','',
    '|KITTI 02 方法|年龄|PnP 失败|覆盖失败 / 全窗口|单帧接受|连续存活|剩余二维对应|接受帧 GT 平移 / 旋转 RMSE|LK＋PnP CPU ms|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    modes={'direct':'原始参考直接 LK','relay':'相邻帧接力','template':'接力后与原图局部复核','velocity':'图像匀速预测初始化直接 LK'}
    for age in (4,8,12):
        for x in dev:
            if int(x['age'])!=age:continue
            rows+=['|'+modes[x['mode']]+f'|{age}|'+'|'.join(pct(f(x,k)) for k in ['pnp_fail','cover_fail','accepted','alive','surviving_tracks'])+'|'+safe(f(x,'accepted_trans'))+' m / '+safe(f(x,'accepted_rot'))+'°|'+f'{f(x,"cpu_ms"):.2f}|']
    rows+=['','同一真值相对运动用该条 Age4 轨迹的统一尺度转入米；多了或少了可接受帧时，单独接受集合上的 RMSE 不宜横比。下面使用两种方法都接受的同一批帧计算误差比。','',
    '|留出视频|窗口|到第 8 帧连续存活，直配 / 接力|共同接受数|共同平移 / 旋转误差比|估算每覆盖一帧的周期成本比|','|---|---:|---:|---:|---:|---:|']
    for scene,x in decision['by_scene'].items():
        s={r['mode']:r for r in data if r['scene']==scene and int(r['age'])==8}
        rows+=[f'|{scene}|{s["relay"]["windows"]}|{pct(f(s["direct"],"alive"))} / {pct(f(s["relay"],"alive"))}|{s["relay"]["common"]}|{safe(x["trans"])} / {safe(x["rot"])}|{safe(x["cost"])}|']
    rows+=['','估算周期从共享参考出发，遇第一次失败或年龄上限时支付一次该场景实测的原生网络计算，加上期间每次 LK＋PnP 的 CPU 时间。没有计入共同的深度投影、参考重建、并发或强制中间写入；真实 FPS 只能由闭环实测。KITTI 02 第 8 帧的直接法和接力法没有共同接受的窗口，无法在那里估计两者匹配质量之比。4 项独立测试的连续存活平均仅提高约 1.9 个百分点。','']
    if (OUT/'surface_held.csv').exists() and (OUT/'surface_dev.csv').exists():
        rs=read('surface_dev.csv')+read('surface_held.csv')
        rows+=['## 三维区域是真的消失，还是点投影太稀？','','从同一张源深度构造四邻点投影，以及相邻深度样本组成的小三角面。三角面透视校正插值，用 z-buffer 保留最近面；拒绝反向面、非正深度和超过 12% 深度跨度的三角面。光度版本还用已到达的当前 RGB 拒绝颜色不一致区域。原基线点继续保留，新增区域全部来自原来为空的像素。以下统计固定年龄 8，只用每隔一个共享参考的预设子集。','',
        '|场景和相机运动|窗口|点覆盖均值|不限断边的并集覆盖|断边＋光度并集覆盖|由低于 0.8 变通过的窗口|新像素对真实网络深度的中位相对误差 / 10% 内比例|','|---|---:|---:|---:|---:|---:|---:|']
        report=[]
        scopes=sorted({r['scene'] for r in rs})
        for scene in scopes:
            for pose in ('gt','relay'):
                rv=[r for r in rs if r['scene']==scene and r['pose']==pose and int(r['age'])==8];groups={p:[r for r in rv if r['policy']==p] for p in ['unrestricted','edge12','edge12_photo']}
                z=groups['edge12_photo'];n=len(z)
                if not z:continue
                avg=lambda dat,key:np.mean([f(r,key) for r in dat])
                # Equal-weight windows; only report depth statistics from evaluated nonempty supports.
                good=[r for r in z if f(r,'native_n')>=8]
                med=lambda arr,k:np.median([f(r,k) for r in arr]) if arr else np.nan
                nr=sum(f(r,'restore')>0 for r in z);nf=sum(f(r,'point')<.8 for r in z)
                rows+=[f'|{scene} / {pose}|{n}|{pct(avg(z,"point"))}|{pct(avg(groups["unrestricted"],"union"))}|{pct(avg(z,"union"))}|{nr}/{nf}|{pct(med(good,"native_absrel")) if good else "—"} / {pct(med(good,"native_prec10")) if good else "—"}（{len(good)} 个窗口）|']
                for po,gr in groups.items():
                    good=[r for r in gr if f(r,'native_n')>=8];sen=[r for r in gr if f(r,'sensor_n')>=8]
                    report.append(dict(scene=scene,pose=pose,age=8,policy=po,n=n,point=avg(gr,'point'),union=avg(gr,'union'),rescued=int(sum(f(r,'restore') for r in gr)),eligible=nf,
                        observed_depth_windows=len(good),depth_absrel=med(good,'native_absrel'),depth_prec10=med(good,'native_prec10'),behind10=med(good,'native_behind10'),
                        sensor_windows=len(sen),sensor_absrel=med(sen,'sensor_absrel'),sensor_prec10=med(sen,'sensor_prec10'),sensor_original_absrel=med(sen,'base_sensor_absrel')))
        from shared import save
        save(OUT/'surface_summary.csv',report)
        rows+=['','GT 行只用于诊断可见范围，接力行只包含其 PnP 成功的窗口。新像素深度与有真实付费网络输出的目标帧比较；在道路上只代表模型深度一致性。Fire 另有独立 RGB-D 真值。原点投影是由存下来的 36×64 深度插值得到的 512×288 近似，三角形测试仍使用同一张源深度的原有采样；这些覆盖数不等于实测路由。所有逐帧像素诊断和 Fire 的独立深度误差保存在 surface_summary.csv。','']
    rows+=['## 与仓库已有方法的关系','','planar_replay 检查平面单应是否干扰姿态估计；ray_aperture 调整网络视觉输入的采样范围；multiwarp 用更早一个真实参考补受遮挡的孔，且仅在单参考匹配已通过后工作。这里先检验如何用原三维参考维持二维对应，再诊断同一表面的投影欠采样。接力角点跟踪属于已有视觉里程计技术。','',
    '## 决定','','接力缩短了 CPU 跟踪部分的耗时，明显改善了部分 KITTI 02 回退。独立视频上的到龄存活和高龄可靠性没有达到冻结门槛，本轮未启动 GPU 对照，也没有更改原系统的三维参考、神经历史或覆盖阈值。']
    if (OUT/'rescued_quality.json').exists():
        v=json.loads((OUT/'rescued_quality.json').read_text())['actual_fallback_rescued']
        rows+=['','## 原始 Age8 路由的逐次配对','','KITTI 02 中直接法确实复现原始回退、接力又成功的 {} 个事件，平均锚龄 {:.2f} 帧。接力 / 原先付费的神经回退的锚到当前帧 GT 平移 RMSE 为 {:.3f} / {:.3f} m，旋转为 {:.3f} / {:.3f}°。'.format(v['n'],v['age'],v['relay_tr_rmse'],v['saved_tr_rmse'],v['relay_rot_rmse'],v['saved_rot_rmse'])]
    if (OUT/'route_transfer.json').exists():
        rows+=['','|其他真实 Age8 时间线|原始回退|重放基线一致时，接力救回 / 损失原成功|','|---|---:|---:|']
        for x in json.loads((OUT/'route_transfer.json').read_text()):
            rows+=[f'|{x["scene"]}|{x["original_fallback"]}|{x["rescue"]} / {x["lost"]}|']
    if (OUT/'point_result_t1.json').exists():
        x=json.loads((OUT/'point_result_t1.json').read_text())
        rows+=['','## 普通帧省时是否全部来自跟踪点数减少？','',
            f'另一个对照固定同一批原始三维点，在六个留出视频的 628 个实际普通帧上，接力 / 直接匹配耗时比为 {x["id"]["geo_cost"]:.3f}。额外精确匹配两个源图每个网格的点数，耗时比仍为 {x["cell"]["geo_cost"]:.3f}。六视频等权，接受率 {x["id"]["delta_accept"]:+.2%}，共同接受帧的 GT 平移 / 旋转误差比分别为 {x["id"]["gtr_trans_ratio"]:.3f} / {x["id"]["gtr_rot_ratio"]:.3f}。室内只省约 4%，少于冻结的每域 5%，未启动在线测速。各视频的绝对毫秒、时延区间和质量结果见 point_report_t1.md。']
    (OUT/'report.md').write_text('\n'.join(rows)+'\n')
if __name__=='__main__':run()
