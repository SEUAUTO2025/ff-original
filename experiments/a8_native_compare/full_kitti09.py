"""Paired per-frame processing latency of original LingBot and A8 on complete KITTI 09."""
from pathlib import Path
import gc,json,sys,time
import cv2,numpy as np,torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/combined_round1'))
from run_combined import Regional,Stream,Tracker,load_model,DATA,uniform_keyframe_ids,dump,gpu_only,summarize_pose,teacher_scale
OUT=ROOT/'outputs/a8_native_kitti09_full'
def stats(dt):
    return dict(fps=float(len(dt)/sum(dt)),mean_ms=float(np.mean(dt)*1000),
                p50_ms=float(np.quantile(dt,.5)*1000),p95_ms=float(np.quantile(dt,.95)*1000))
@torch.inference_mode()
def run(model,frames,gt,commits,policy,rep):
    path=OUT/f'{policy}_r{rep}.npz'
    if path.with_suffix('.json').exists():return
    cv2.setRNGSeed(42);torch.manual_seed(42);gpu_only()
    stream=Regional(model,'matching');model._stream=stream
    tracker=None
    if policy=='a8':
        tracker=Tracker(stream,'stock_relay',False);stream.estimate=tracker.estimate
    poses=[];actions=[];times=[];expected_outputs=0
    try:
        for i,fr in enumerate(frames):
            stream.rid=i
            c=bool(commits[i])
            # Both branches operate causally. Each iteration receives only fr.
            torch.cuda.synchronize();t0=time.perf_counter()
            if policy=='native' or c or i-stream.anchor_id>=8:
                pred=Stream.online(stream,fr,persistent=c)
                if policy=='a8' and pred is not None:stream.anchor_update(fr,pred)
                act='write' if c else 'read'
            else:
                pred=stream.online(fr,persistent=False)
                act='match' if stream.tracked else 'fallback'
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-t0
            # Save only poses for scoring, after stopping the per-frame timer. Native DPT still runs.
            if pred is not None:
                poses.extend(pred['poses_c2w'].reshape(-1,4,4).float().cpu().numpy().copy())
                assert 'depth' in pred and 'depth_conf' in pred
            actions.append(act);times.append(elapsed)
            if (i+1)%400==0:print('frame',policy,rep,i+1,'/',len(frames),flush=True)
        assert len(poses)==len(frames) and stream._count==int(commits.sum());gpu_only()
    finally:
        stream.close()
        if tracker is not None:del stream.estimate;tracker.s=None
    poses=np.array(poses);actions=np.array(actions);times=np.array(times)
    tmp=path.with_suffix('.part.npz')
    np.savez_compressed(tmp,poses=poses,actions=actions,seconds=times,commits=commits);tmp.replace(path)
    scale=teacher_scale(poses,gt);quality=summarize_pose(poses,gt,scale)
    audit={}
    if policy=='a8':
        with np.load(ROOT/'outputs/write_value_round1/combined/kitti-09/r0/a8_relay.npz') as z:
            ref=z['poses'];n=len(ref)
            refact=np.array([{'dense_read':'read','dense_write':'write','match':'match','fallback':'fallback'}[a] for a in z['actions']])
            np.testing.assert_array_equal(actions[:n],refact)
            np.testing.assert_allclose(poses[:n],ref,atol=1e-5,rtol=1e-5)
            audit.update(first_448_actions_exact=True,first_448_max_pose_delta=float(abs(ref-poses[:n]).max()))
    else:
        ref=np.load(ROOT/'evaluation/lingbot2_vs_abot_20261130/results/kitti/09/lingbot2/poses_raw.npy')
        audit.update(archived_native_max_pose_delta=float(abs(ref-poses).max()))
    if rep:
        with np.load(OUT/f'{policy}_r0.npz') as z:
            np.testing.assert_array_equal(actions,z['actions']);np.testing.assert_array_equal(poses,z['poses'])
    row=dict(seq='kitti/09',frames=len(frames),rep=rep,policy=policy,steady=stats(times[64:]),prefix_64_512=stats(times[64:512]),all=stats(times),
             full=int((actions!='match').sum()),fallback=int((actions=='fallback').sum()),permanent_writes=int(commits.sum()),counts={str(k):int((actions==k).sum()) for k in set(actions)},audit=audit,**quality)
    dump(path.with_suffix('.json'),row)
    print('RESULT',json.dumps(row),flush=True)
def report():
    paths=sorted(OUT.glob('*_r*.json'));rows=[json.loads(p.read_text()) for p in paths]
    pairs=[r for r in (0,1) if {x['policy'] for x in rows if x['rep']==r}=={'native','a8'}]
    if not pairs:return
    selected={p:[x for x in rows if x['rep'] in pairs and x['policy']==p] for p in ('native','a8')}
    with np.load(OUT/'native_r0.npz') as z:npose=z['poses']
    with np.load(OUT/'a8_r0.npz') as z:apose=z['poses'];commits=z['commits']
    write_delta=float(np.max(np.abs(npose[commits]-apose[commits])));assert write_delta<1e-4
    def pooled(policy,s):
        return 1/np.mean([1/x[s]['fps'] for x in selected[policy]])
    summary=dict(paired_repetitions=pairs,write_pose_max_abs_delta=write_delta)
    for s in ('steady','all','prefix_64_512'):
        summary[s]={p:pooled(p,s) for p in selected}
        summary[s]['speedup']=summary[s]['a8']/summary[s]['native']
    dump(OUT/'comparison.json',summary)
    md=['# KITTI 09 完整序列：逐帧 LingBot 与 A8 接力','','原分辨率 512×288，1,591 帧，单卡 RTX PRO 6000 Blackwell。两种方法都以原版相同权重和深度头运行，使用相同 Uniform320 持久写入。输入 GPU 张量已就绪后开始逐帧同步计时，记录模型、A8 的匹配、必要的数据交换及失败回退；计时截止于本帧处理完成，保存预测用于评分在计时外。原版每帧调用网络深度头，A8 匹配帧以几何投影生成深度。','',
        f'完成配对测速 {len(pairs)} 轮。主指标排除前 64 帧，覆盖余下 1527 帧，重复轮次按总耗时合并，ATE 在全部 1591 帧分别作 Sim(3) 对齐，相邻平移 RPE 使用各自尺度。','',
        '|配置|处理 FPS ↑|平均 ms/帧 ↓|ATE m ↓|平移 RPE m ↓|旋转 RPE ° ↓|完整前向涉及帧数|匹配回退数|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for p,rs in selected.items():
        r=rs[0];f=pooled(p,'steady')
        md.append(f"|{p}|{f:.2f}|{1000/f:.2f}|{r['ate_local_sim3_m']:.4f}|{r['rpe_translation_m']:.4f}|{r['rpe_rotation_deg']:.4f}|{r['full']}|{r['fallback']}|")
    md+=['',f"稳态加速 **{summary['steady']['speedup']:.3f}×**；全帧加速 {summary['all']['speedup']:.3f}×。两组在所有持久写入处的位姿最大元素差 {write_delta:.2g}。帧动作、耗时、原始位姿和逐次测速结果在同目录。"]
    (OUT/'report.md').write_text('\n'.join(md)+'\n')
def main():
    cv2.setNumThreads(2);torch.set_num_threads(2);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    meta=json.loads((DATA/'kitti/09/manifest.json').read_text())
    gt=np.load(meta['gt']);N=meta['frames'];assert N==len(meta['images'])==len(gt)==1591
    commits=np.zeros(N,bool);commits[uniform_keyframe_ids(N,prefix=8)]=True
    weights=ROOT/'weight/lingbot-map-v2-base-streaming'
    model=load_model(weights/'model_weights.pt',config=weights/'config.json',compile=True,depth=True,max_frames=1024,device='cuda')
    model.warmup(json.loads((DATA/'kitti/07/manifest.json').read_text())['images'][:10],output_device='cuda');gpu_only()
    print('preparing tensors',flush=True)
    frames=[model.prepare(p).to(model.device) for p in meta['images']]
    torch.cuda.synchronize()
    for rep,order in enumerate((('a8','native'),('native','a8'))):
        for policy in order:
            gc.collect();torch.cuda.empty_cache();run(model,frames,gt,commits,policy,rep);report()
    (OUT/'done').touch()
if __name__=='__main__':main()
