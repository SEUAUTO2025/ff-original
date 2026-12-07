"""Change only the intermediate committed history, keep query/prefix/suffix images identical."""
from pathlib import Path
import sys,json,math
import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/lingbot_motion_pilot'))
from model_probe import load_probe_model
from data_geometry import open_sequence
OUT=ROOT/'outputs/lingbot_history_effect'
# Six widely distributed vs six trailing observations; common first eight and six last.
MIDS={'spread':[12,19,26,33,40,47],'recent':[42,43,44,45,46,47],'anchor_only':[]}
SUP=[48,50,52,54,56,58]
# calibration reads occur AFTER all memories have been written, before scored frames
REF=[59,60,61]; TEST=list(range(62,74))
SPLIT={'7scenes/chess_seq-03':[24,160],'7scenes/fire_seq-03':[24,160],
       '7scenes/pumpkin_seq-07':[24,160],'7scenes/redkitchen_seq-03':[24,160],
       'kitti/02':[400,1100],'kitti/07':[88,480]}
def save(path,obj):t=path.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False));t.replace(path)
@torch.inference_mode()
def branch(model,seq,start,ids):
 P=[];Z=[]
 with model.create_stream(output_device='cuda') as s:
  for j in [*range(8),*ids,*SUP,*REF,*TEST]:
   key=j not in REF and j not in TEST;out=s.online(str(seq.images[start+j]),persistent=key)
   if key:continue
   P.append(out['poses_c2w'].reshape(4,4).float().cpu().numpy().copy())
   Z.append(out['depth'].reshape(288,512)[2::4,2::4].float().cpu().numpy().copy())
 return np.array(P),np.array(Z)
def apply_analysis(a,b):
 PA,ZA=a;PB,ZB=b;cut=len(REF)
 assert np.isfinite(ZA).all() and np.isfinite(ZB).all() and min(ZA.min(),ZB.min())>0
 # Same RGB/pixels, so no spatial reprojecting of teacher outputs is required.
 E=np.log(ZA.astype(float)/ZB);e=E[cut:]
 scalar=E[:cut].mean();past_field=E[:cut].mean(axis=0)
 rms=lambda q:float(np.sqrt(np.mean(q*q)))
 logs={'depth_none':e,'depth_past_scale':e-scalar,'depth_past_field':e-past_field,
       'depth_wrong_field':e+past_field,'depth_oracle_scale':e-e.mean((1,2),keepdims=True)}
 h,w=e.shape[1:];tile=e.reshape(len(e),6,h//6,8,w//8);smooth=tile.mean((2,4),keepdims=True)
 logs['depth_oracle_6x8']=tile-smooth
 rA,rB=Rot.from_matrix(PA[:,:3,:3]),Rot.from_matrix(PB[:,:3,:3]);rot_map=rA*rB.inv()
 # Past-only global coordinate correction A≈T(B), scale via depth (no current labels).
 M=rot_map[:cut].mean();s=np.exp(scalar)
 X,Y=PA[:,:3,3],PB[:,:3,3];t=(X[:cut]-s*M.apply(Y[:cut])).mean(0)
 def norms(r):return float(np.sqrt(np.mean(np.sum(r*r,axis=-1))))
 err0=lambda rr:float(rms(np.degrees(rr.magnitude())))
 out={k:rms(v) for k,v in logs.items()}
 out.update(rot_none_deg=err0(rot_map[cut:]),rot_past_deg=err0(rA[cut:]*(M*rB[cut:]).inv()),
            trans_none=norms(X[cut:]-Y[cut:]),trans_past=norms(X[cut:]-(s*M.apply(Y[cut:])+t)),
            # rotation increments are gauge-invariant, common world change can't fix them.
            rot_step_deg=err0((rA[cut:-1].inv()*rA[cut+1:]).inv()*(rB[cut:-1].inv()*rB[cut+1:])))
 return out
def report(rows):
 methods=['recent','anchor_only'];keys=['depth_none','depth_past_scale','depth_past_field','depth_wrong_field','depth_oracle_scale','depth_oracle_6x8','rot_none_deg','rot_past_deg','rot_step_deg']
 tab=[]
 for suite in ('indoor','road','all'):
  for m in methods:
   data=[x for x in rows if x['branch']==m and (suite=='all' or x['suite']==suite)]
   if not data: continue
   vals={k:float(np.mean([x[k] for x in data])) for k in keys}
   tab.append(dict(suite=suite,branch=m,clips=len(data),**vals))
 save(OUT/'results.json',dict(rows=rows,summary=tab))
 parts=['# 固定当前图像，干预长期历史：LingBot 原生模型诊断','', '数值为两个完整模型读取不同历史时的输出差异，不是相对 GT 的精度，也不是加速。深度列为每段 log 深度差的 RMS 乘 100 后对片段等权。所有可用校正只拟合过去 3 个只读帧，12 个后续只读帧独立评估；理想上界使用当前完整双输出，仅用于诊断。','', '| 数据 | 历史对照 | 段数 | 深度未校正 | 过去尺度 | 过去空间误差图 | 错号误差图 | 当前最佳尺度 | 当前最佳 6×8 分块 | 旋转差 ° | 校正后旋转差 ° | 相邻旋转差 ° |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in tab:
  nums=[(100 if k.startswith('depth') else 1)*r[k] for k in keys];parts.append('| '+' | '.join([r['suite'],r['branch'],str(r['clips'])]+[f'{z:.3f}' for z in nums])+' |')
 (OUT/'report.md').write_text('\n'.join(parts)+'\n')
def main():
 torch.set_num_threads(2);model=load_probe_model();rows=[];raw=OUT/'outputs';raw.mkdir(exist_ok=True)
 for s,starts in SPLIT.items():
  seq=open_sequence(s)
  for st in starts:
   branches={}
   for m,ids in MIDS.items():
    f=raw/f"{s.replace('/','_')}_{st}_{m}.npz"
    if not f.exists():
     pa,za=branch(model,seq,st,ids);np.savez_compressed(f,P=pa,Z=za)
    with np.load(f) as ar:branches[m]=ar['P'],ar['Z']
   for m in ['recent','anchor_only']:
    rows.append(dict(sequence=s,start=st,suite='road' if s.startswith('kitti') else 'indoor',branch=m,**apply_analysis(branches['spread'],branches[m])))
   report(rows);print(s,st,'scored',flush=True)
if __name__=='__main__':main()
