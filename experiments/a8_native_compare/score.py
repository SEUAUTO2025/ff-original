"""Score matched native and sparse routes using the established reconstruction metrics."""
import csv,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'experiments/relay_round1'),str(ROOT/'experiments/key4_refresh_value')]
from live_score import indoor
from metrics import teacher_scale,summarize_pose
OUT=ROOT/'outputs/a8_native_compare'
DATA=ROOT/'evaluation/lingbot2_vs_abot_20261130/data'
POLICIES=('native','key4','a8')
def write_csv(name,rows):
    with (OUT/name).open('w') as f:
        writer=csv.DictWriter(f,dict.fromkeys(k for row in rows for k in row))
        writer.writeheader();writer.writerows(rows)
def main():
    seqs=['kitti/09','7scenes/pumpkin','vbr/colosseo_train0_processed_aligned']
    agg=[]
    for seq in seqs:
        base=OUT/seq.replace('/','-')
        gt=np.load(json.loads((DATA/seq/'manifest.json').read_text())['gt'])[:160]
        with np.load(base/'r0/native.npz') as z:ref=z['poses']
        scale=teacher_scale(ref,gt)
        archive=ROOT/'outputs/write_value_round1/combined'/seq.replace('/','-')/'r0/a8_relay.npz'
        with np.load(archive) as z:
            ref_a8=z['poses'][:160];ref_actions=z['actions'][:160]
        action_map=dict(dense_read='read',dense_write='write',match='match',fallback='fallback')
        ref_actions=np.array([action_map[a] for a in ref_actions])
        paths=[];rows=[]
        for policy in POLICIES:
            first={}
            for rep in range(2):
                path=base/f'r{rep}'/(policy+'.npz')
                with np.load(path) as z:
                    poses=z['poses'];dt=z['times'][32:]; actions=z['actions']
                    if policy=='a8':
                        np.testing.assert_array_equal(ref_actions,actions)
                        np.testing.assert_allclose(ref_a8,poses,atol=1e-5,rtol=1e-5)
                    if rep==0:first={k:z[k] for k in ['depth','poses','K','actions']}
                    else:
                        for k,v in first.items():np.testing.assert_array_equal(v,z[k])
                m=summarize_pose(poses,gt,scale,native_poses=ref)
                own=summarize_pose(poses,gt,teacher_scale(poses,gt))
                m.update(rpe_t_own=own['rpe_translation_m'],policy=policy,rep=rep,seq=seq,frames=len(poses),full_frames=int((actions!='match').sum()),fallback=int((actions=='fallback').sum()),system_fps=1/dt.sum(axis=1).mean(),pipeline_fps=1/dt[:,1].mean())
                rows.append(m);paths.append(path)
        if seq.startswith('7scenes'):
            indoor(paths,rows,seq=seq,filename='pumpkin_geometry.csv',outdir=OUT)
        for policy in POLICIES:
            pair=[r for r in rows if r['policy']==policy];m=pair[0].copy();m.pop('rep')
            for stage in ['system_fps','pipeline_fps']:
                m[stage]=1/np.mean([1/x[stage] for x in pair])
                m[stage+'_r0']=pair[0][stage];m[stage+'_r1']=pair[1][stage]
            agg.append(m)
        print('SCORED',seq,flush=True)
    write_csv('per_scene.csv',agg)
    rows=['# LingBot-Map v2 逐帧完整推理、固定 Key4 与 A8 接力','',
          'RTX PRO 6000 Blackwell 单卡，原始 512×288，按完整序列长度选 Uniform320。各序列均取前 160 帧，位姿按全部 160 帧评分。三个方法在同一进程中轮换顺序、正反各跑一次，速度按两次耗时合并，排除各次前 32 帧。端到端计时从读取已进操作系统页缓存的 RGB 文件开始，到位姿、位姿编码、内参、完整深度和置信度回到 CPU 为止。模型＋跟踪计时从 RGB 位于 GPU 后到 GPU 完成预测。三者使用相同模型、编译配置和输入输出。','',
          '|片段|策略|端到端 FPS ↑|模型＋跟踪 FPS ↑|ATE m ↓|平移 RPE m ↓|旋转 RPE ° ↓|F1@5cm % ↑|',
          '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in agg:
        f1=f"{r['f1_5cm']:.2f}" if 'f1_5cm' in r else '—'
        rows.append(f"|{r['seq']}|{r['policy']}|{r['system_fps']:.2f}|{r['pipeline_fps']:.2f}|{r['ate_local_sim3_m']:.4f}|{r['rpe_t_own']:.4f}|{r['rpe_rotation_deg']:.4f}|{f1}|")
    rows+=['','ATE 采用每种方法各自的 Sim(3) 对齐，平移 RPE 使用对应尺度。另存共用原版轨迹对齐下的 ATE/RPE。7Scenes 室内点云使用配准 RGB-D，深度每五帧取样、图像每八像素取样，Sim(3)＋ICP 后测定。A8 在三个片段的动作和位姿已同既有 384/448 帧 A8 实验的相同前缀核对。','']
    for base in ('native','key4'):
        pair=[([r for r in agg if r['seq']==s and r['policy']=='a8'][0],[r for r in agg if r['seq']==s and r['policy']==base][0]) for s in seqs]
        for k in ['system_fps','pipeline_fps']:
            ratios=[a[k]/b[k] for a,b in pair]; rows.append(f"A8 / {base} 的 {k} 三场景等权几何均值为 {np.exp(np.mean(np.log(ratios))):.3f}×。")
    (OUT/'report.md').write_text('\n'.join(rows)+'\n')
if __name__=='__main__':main()
