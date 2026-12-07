"""Score genuine per-frame pose and depth, indoor RGB-D and prefix-adjusted paired direct/relay FPS."""
import csv,hashlib,importlib.util,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/write_value_round1/relay/live';DATA=ROOT/'evaluation/lingbot2_vs_abot_20261130/data'
src=importlib.util.spec_from_file_location('registered_eval',ROOT/'evaluation/lingbot2_vs_abot_20261130/score.py')
G=importlib.util.module_from_spec(src);src.loader.exec_module(G)
def write(name,rows):
    allkeys=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,allkeys);w.writeheader();w.writerows(rows)
def matching_similarity(r1,r2):return float(np.exp(np.mean(np.log(np.array(r1)/np.array(r2)))))
def indoor(paths,rows,seq='7scenes/chess',filename='chess_geometry.csv',outdir=None):
    m=json.loads((DATA/seq/'manifest.json').read_text());GT=np.load(m['gt'])
    u,v=np.meshgrid(np.arange(4,512,8),np.arange(4,288,8))
    x=np.rint((u+.5)/.8-.5).astype(int);y=np.rint((v+48+.5)/.8-.5).astype(int)
    truth=[];info=[]
    n=next(r['frames'] for r in rows if r['seq']==seq)
    for i in range(0,n,5):
        f=Path(m['images'][i]);depth=G.registered_depth(f.with_name(f.name.replace('.color.png','.depth.png')))[y,x];ok=depth>0;z=depth[ok]
        q=np.c_[(x[ok]-320)*z/525,(y[ok]-240)*z/525,z]
        truth.append(q@GT[i,:3,:3].T+GT[i,:3,3]);info.append((i,ok,z))
    target=np.concatenate(truth);colors=np.zeros_like(target);gv,_=G.voxel(target,colors)
    cache={};results=[]
    for path,r in zip(paths,rows):
        if r['seq']!=seq:continue
        with np.load(path.with_suffix('.npz')) as z:P=z['poses'];D=z['depth'];K=z['K']
        sh=hashlib.sha256();sh.update(P.tobytes());sh.update(D.tobytes());sh.update(K.tobytes());key=sh.hexdigest()
        if key not in cache:
            pts=[];absrel=[]
            for i,ok,gt in info:
                d=D[i][ok].astype(float);k=K[i];xx=(u[ok]-k[0,2])/k[0,0];yy=(v[ok]-k[1,2])/k[1,1]
                q=np.c_[xx*d,yy*d,d];pts.append(q@P[i,:3,:3].T+P[i,:3,3]);absrel.append(np.mean(abs(r['native_scale']*d-gt)/gt))
            pp=np.concatenate(pts);pv,_=G.voxel(G.transform(pp,*G.sim3(pp,target)),colors);aligned,_,_=G.icp(pv,gv)
            geom=G.cloud_metrics(aligned,gv)
            cache[key]=dict(depth_absrel_gt_pct=100*np.mean(absrel),f1_5cm=geom['f1_05_percent'],f1_25cm=geom['f1_25_percent'],**geom)
        r.update(cache[key]);results.append(dict(period=r.get('period',r.get('H')),policy=r['policy'],rep=r['rep'],**cache[key]))
    if outdir is None:write(filename,results)
    else:
        with (outdir/filename).open('w') as f:
            w=csv.DictWriter(f,results[0]);w.writeheader();w.writerows(results)
def main():
    paths=sorted(p for p in OUT.glob('*/r*/*.json') if not p.name.startswith('anchors-'));rows=[json.loads(p.read_text()) for p in paths]
    assert len(rows)==80,len(rows)
    indoor(paths,rows)
    write('all_runs.csv',rows)
    scenes=sorted(set(r['seq'] for r in rows));res=[]
    for scene in scenes:
        for H in (4,8):
            sub=[r for r in rows if r['seq']==scene and r['period']==H]
            for cmp,arm,ref in [('fixed-full','fixed_relay','fixed_direct'),('fixed-ID','fixed_relay','fixed_equal'),('live','stock_relay','stock_direct')]:
                A=sorted([r for r in sub if r['policy']==arm],key=lambda r:r['rep']);B=sorted([r for r in sub if r['policy']==ref],key=lambda r:r['rep'])
                assert len(A)==len(B)==2
                def avg(q,k):return float(np.mean([x[k] for x in q]))
                def fps(q,k):return float(1/np.mean([1/x[k] for x in q]))
                val=dict(scene=scene,H=H,comparison=cmp,frames=A[0]['frames'],arm=arm,reference=ref,
                    fps_arm=fps(A,'system_fps'),fps_ref=fps(B,'system_fps'),speedup=fps(A,'system_fps')/fps(B,'system_fps'),
                    repeat0=A[0]['system_fps']/B[0]['system_fps'],repeat1=A[1]['system_fps']/B[1]['system_fps'],
                    pipeline_arm=fps(A,'pipeline_fps'),pipeline_ref=fps(B,'pipeline_fps'),pipeline_ratio=fps(A,'pipeline_fps')/fps(B,'pipeline_fps'),
                    ate_arm=avg(A,'ate_common_m'),ate_ref=avg(B,'ate_common_m'),ate_local_arm=avg(A,'ate_local_sim3_m'),ate_local_ref=avg(B,'ate_local_sim3_m'),
                    rot_arm=avg(A,'rpe_rotation_deg'),rot_ref=avg(B,'rpe_rotation_deg'),tr_arm=avg(A,'rpe_translation_m'),tr_ref=avg(B,'rpe_translation_m'),
                    fallback_arm=np.mean([r['counts'].get('fallback',0) for r in A]),fallback_ref=np.mean([r['counts'].get('fallback',0) for r in B]),
                    peak_arm=avg(A,'peak_alloc_gib'),peak_ref=avg(B,'peak_alloc_gib'))
                for k in ['f1_5cm','f1_25cm','depth_absrel_gt_pct']:
                    if k in A[0]:val[k+'_arm']=avg(A,k);val[k+'_ref']=avg(B,k)
                res.append(val)
    write('paired.csv',res)
    tx=['# 固定三维参考的二维接力：真实单卡速度与质量','','这里将图像文件读入、解码、调整尺寸、上传、LingBot 计算、匹配与回退、完整深度和位姿返回 CPU 都计入 FPS。输入尺寸为 512×288，输出每帧均有位姿与深度。每个条件使用相同源图，正序与反序各一次，计时去掉前 32 帧，质量使用全部帧。冻结过的两次 CPU 判定仍然保留，本次测的是独立的端到端问题。','',
        '固定参考时，普通帧失败仍支付一次原生网络预测，三维参考按预定的真实写入和读出表更新。每个真实参考的点、深度、内参与位姿逐次核验。等点直接法使用接力在上一帧已经保留的原始点 ID，提前读取这些索引的费用未计入，以便让直接法有一个强对照。实用路由中，回退会立即重建三维参考，两个策略可以产生不同的后续参考。所有条件的永久 Uniform320 写入都由真实网络完成。','',
        '|留出视频 / 难例|年龄|对照|图像→CPU FPS，直接→接力|加速|正/反顺序倍数|仅模型＋跟踪倍数|共同 ATE m，直接→接力|相邻旋转 RPE°，直接→接力|回退数，直接→接力|','|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    order=['kitti/08','vbr/spagna_train0_processed_aligned','7scenes/chess','kitti/02']
    for scene in order:
        for q in [r for r in res if r['scene']==scene]:
            tx+=['|{}|{}|{}|{:.2f}→{:.2f}|{:.3f}×|{:.3f}/{:.3f}|{:.3f}|{:.4f}→{:.4f}|{:.3f}→{:.3f}|{:.0f}→{:.0f}|'.format(scene,q['H'],q['comparison'],q['fps_ref'],q['fps_arm'],q['speedup'],q['repeat0'],q['repeat1'],q['pipeline_ratio'],q['ate_ref'],q['ate_arm'],q['rot_ref'],q['rot_arm'],q['fallback_ref'],q['fallback_arm'])]
    tx+=['','fixed-full 为共同参考、原始点数直接法；fixed-ID 为共同参考、完全等点直接法；live 为真实回退后重设参考。','',
         '|年龄 / 对照|三个留出视频等权端到端倍数|三个留出视频等权模型＋跟踪倍数|Chess F1@5cm，直接→接力|Chess F1@25cm，直接→接力|','|---|---:|---:|---:|---:|']
    for H in [4,8]:
        for c in ['fixed-full','fixed-ID','live']:
            vs=[r for r in res if r['H']==H and r['comparison']==c and r['scene']!='kitti/02'];ind=next(x for x in vs if x['scene']=='7scenes/chess')
            tx+=['|{} / {}|{:.3f}×|{:.3f}×|{:.2f}→{:.2f}|{:.2f}→{:.2f}|'.format(H,c,np.exp(np.log([q['speedup'] for q in vs]).mean()),np.exp(np.log([q['pipeline_ratio'] for q in vs]).mean()),ind['f1_5cm_ref'],ind['f1_5cm_arm'],ind['f1_25cm_ref'],ind['f1_25cm_arm'])]
    tx+=['','仅 KITTI02 为预先知道问题的难例；其余三条是该策略的预设短段，不能替代完整数据集。Chess 从每五帧一次的相同像素与已配准 RGB-D 重建，统一点云采样并分别 Sim(3)＋ICP 后评 F1。完整计时、GT 位姿和平移 RPE、输出及内存记录均在同目录。']
    (OUT/'report.md').write_text('\n'.join(tx)+'\n');(OUT/'scoring_done').touch()
if __name__=='__main__':main()
