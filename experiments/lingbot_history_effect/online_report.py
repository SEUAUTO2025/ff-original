from pathlib import Path
import json,numpy as np
p=Path(__file__).resolve().parents[2]/'outputs/lingbot_history_effect/online'
scenes=['07','fire_seq-03']
table={};checks={}
for s in scenes:
 row={}
 for m in ('full','cheap','probe8'):
  files=sorted(p.glob(f'{s}_{m}_[01].json'))
  if not files:continue
  results=[json.loads(f.read_text()) for f in files]
  r={k:float(np.mean([z[k] for z in results])) for k in ['ate_m','rpe_rotation_deg','fps','p95_ms','peak_GiB']}
  if all('depth_absrel_pct'in z for z in results):r['depth_absrel_pct']=float(np.mean([z['depth_absrel_pct'] for z in results]))
  # Same frame counts: pool durations, preserving the actual mean elapsed time.
  r['fps']=float(1/np.mean([1/z['fps'] for z in results]));r['fps_reps']=[z['fps'] for z in results]
  row[m]=r
 if row:table[s]=row
 pre=[p/f'{s}_{m}_0.npz' for m in ('full','cheap','probe8')]
 if not all(f.exists() for f in pre):continue
 a,b,c=[np.load(f) for f in pre];k=c['key'];h=c['probe'];trans=~k&~h
 checks[s]=dict(probes=int(h.sum()),writes=int(k.sum()),ordinary_unprobed=int(trans.sum()),committed_pose_max_error=float(np.abs(c['pose'][k]-a['pose'][k]).max()),committed_depth_max_error=float(np.abs(c['depth'][k]-a['depth'][k]).max()),probe_pose_max_error=float(np.abs(c['pose'][h]-a['pose'][h]).max()),nonprobe_depth_max_error_vs_cheap=float(np.abs(c['depth'][trans]-b['depth'][trans]).max()),median_ms_by_role={m:dict(write=float(1000*np.median(v['times_s'][k])),probe=float(1000*np.median(v['times_s'][h])),other=float(1000*np.median(v['times_s'][trans]))) for m,v in zip(['full','cheap','probe8'],[a,b,c])})
 lines=[]
lines=['# 512 固定分辨率：完整读取、压缩读取与在线探针','', '每段用当前场景连续前 96 帧预热；前 8 帧全部初始化，此后每两帧写一次；计时开始时相同的 52 个提交帧。随后连续 96 帧，每 4 帧写一次，24 次提交、72 次普通读取。所有提交使用完整读取；普通帧只压缩历史窗口中除最近 16 帧外的旧 patch K/V，每个 2×2 取一个，初始 8 锚点不压缩。普通读取每 8 帧执行一次真实双前向，估算本体坐标下低→全精姿态偏差，后续普通帧沿用，不改历史。探针帧直接输出完整位姿及深度，其余普通帧保留压缩读取的深度。','', '输入预先放在 GPU；逐帧同步，计时含原生位姿与深度头、必要的双前向、偏差计算和应用；不含读图和保存到 CPU。相同编译、相同分页写入实现、相同 GPU，三种方案两轮反序；RPE 为逐相邻帧，短段逐段 Sim3 对齐 ATE；深度以各自相同轨迹尺度校正。','', '| 片段 | 方法 | 平均 FPS | 两次 FPS | P95 ms | ATE m | 旋转 RPE ° | 深度 AbsRel % |','|---|---|---:|---|---:|---:|---:|---:|']
for s,rs in table.items():
 for m,v in rs.items():
  fps=' / '.join(f'{n:.2f}' for n in v['fps_reps']);dep=v.get('depth_absrel_pct');dep='—' if dep is None else f'{dep:.3f}'
  lines.append(f"| {s} | {m} | {v['fps']:.2f} | {fps} | {v['p95_ms']:.2f} | {v['ate_m']:.5f} | {v['rpe_rotation_deg']:.4f} | {dep} |")
(p/'report.md').write_text('\n'.join(lines)+'\n');(p/'checks.json').write_text(json.dumps(checks,indent=2))
print('\n'.join(lines[-7:]))
