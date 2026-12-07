"""Measure whether angular jitter is concentrated at read/write switches."""
import json
import numpy as np
import internal_report as ir
import region_report as rr
from score import pose_score


def main():
    official=list(rr.read(ir.OFFICIAL/'clips.json'))
    rr.CLIPS.update(dict.fromkeys(ir.INDOOR[-2:]+[ir.ROAD[-1]],'region_new'))
    rr.CLIPS.update(dict.fromkeys(official,'internal_official'))
    plans=[('384','fast_region.uniform_384','differential.temporal_first_384'),
           ('448','uniform_budget.w448','differential.temporal_first_448'),
           ('384 方向校正','fast_region.uniform_384','temporal_secant.adapt_first_384')]
    lines=['# 相邻帧旋转误差来自哪些帧对','',
           '每个片段内按前后两帧是否提交到记忆划分，相同类型以该片段的均方根角误差计，表中按包含该类帧对的片段等权。最后一列按全部配对直接累加角误差平方，计算跨越写入边界的帧对占新增平方误差的比例。基线与候选采用相同分辨率。']
    for label,seqs,base in [('KITTI 三段',ir.ROAD,ir.REFERENCE_ROOT),('已有室内五段',ir.INDOOR,ir.REFERENCE_ROOT),('新增室内四段',official,ir.OFFICIAL)]:
        rows=[]
        for name,control,candidate in plans:
            moments=[]
            for seq in seqs:
                fp=rr.RAW/rr.CLIPS[seq]
                if not all((fp/m/seq/'poses.npy').exists() for m in [control,candidate]):break
                meta=rr.read(fp/control/seq/'meta.json')
                raw=np.array(meta['raw_ids']); keys=np.isin(raw,meta['commit_ids'])
                gt=np.load(rr.read(base/'data'/seq/'manifest.json')['gt'])[raw]
                poses=[np.load(fp/m/seq/'poses.npy') for m in (control,candidate)]
                errors=[pose_score(p,gt)[-1] for p in poses]
                cross=keys[:-1]!=keys[1:]
                regular=~keys[:-1]&~keys[1:]
                rm=lambda a,m:np.sqrt(np.mean(a[m]**2)) if m.any() else np.nan
                dif=errors[1]**2-errors[0]**2
                moments.append([rm(v,mask) for mask in (regular,cross) for v in errors]+
                               [np.array_equal(poses[0][keys],poses[1][keys]),dif[cross].sum(),dif.sum(),cross.sum(),len(cross)])
            if len(moments)!=len(seqs):continue
            v=np.asarray(moments); mean=np.nanmean(v,axis=0)
            rows.append([name,*[f'{a:.3f}' for a in mean[:4]],f'{int(v[:,4].sum())}/{len(v)}',
                         f'{v[:,7].sum()/v[:,8].sum():.1%}',f'{v[:,5].sum()/v[:,6].sum():.1%}' if v[:,6].sum()>0 else '—'])
        lines+=['','## '+label,'']
        rr.table(lines,['宽度','普通→普通 基线 °','普通→普通 候选 °','普通↔关键 基线 °','普通↔关键 候选 °','关键帧矩阵逐位一致','跨边界帧对比例','跨边界新增误差占比'],rows)
    ir.save(ir.OUT/'shortcut_pose_audit.md','\n'.join(lines)+'\n')


if __name__=='__main__':main()
