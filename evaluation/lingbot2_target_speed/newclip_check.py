"""Evaluate the predeclared new clips and the within-forward residual on routed tiles."""
import json

import numpy as np

import region_report as report
from score import sim3


def same_pass(seq,folder):
    meta, _, raw, gt=report.clip_data(seq)
    ids, _, truth, ordinary=report.depth_grid(seq)
    with np.load(folder/'depth_samples.npz') as saved:
        if 'routed_tiles' not in saved or 'same_pass_coarse' not in saved:return None
        np.testing.assert_array_equal(saved['ids'],ids)
        fine=saved['depth'].astype(float)
        coarse=saved['same_pass_coarse'].astype(float)
        selected=saved['routed_tiles'].reshape(len(ids),6,8).repeat(6,axis=1).repeat(8,axis=2)
    mask=np.isin(raw,meta['commit_ids'])
    pose=np.load(folder/'poses.npy')
    scale=sim3(pose[mask,:3,3],gt[mask,:3,3])[0]
    valid=ordinary[:,None,None] & np.isfinite(truth) & (truth>0)
    result={}
    for name,domain in [('selected',selected),('outside',~selected),('all',np.ones_like(selected))]:
        keep=valid & domain
        if not keep.any():continue
        err_f=np.zeros_like(fine)
        err_c=np.zeros_like(coarse)
        err_f[keep]=np.abs(fine[keep]*scale-truth[keep])/truth[keep]
        err_c[keep]=np.abs(coarse[keep]*scale-truth[keep])/truth[keep]
        change=(err_c-err_f).sum(axis=(1,2))
        result[name]=dict(samples=int(keep.sum()),absrel_before_percent=100*err_c.sum()/keep.sum(),
                          absrel_after_percent=100*err_f.sum()/keep.sum(),
                          frames_improved=int((change>0).sum()),frames_worse=int((change<0).sum()),
                          different_samples=int(np.count_nonzero(fine[keep]!=coarse[keep])))
    return result


def main():
    protocol=report.read(report.OUT/'newclip_protocol.json')
    scenes=protocol['sequences']
    for seq in scenes:report.CLIPS[seq]='region_new'
    lines=['# 冻结候选后的片段复核','',
           '所有方法逐帧运行原模型的位姿头和深度头，测试顺序与候选名单见 newclip_protocol.json。每段预热 64 帧，再连续评测 256 帧。深度 AbsRel 只计普通帧。每种方法用自己的关键帧中心拟合一个统一的 Sim(3) 给点云及深度定尺度。','']
    residuals=[]
    for seq,(first,last) in scenes.items():
        lines.extend([f'## {seq} · {first}–{last}',''])
        rows=[]
        for method in protocol['models']:
            dest=report.RAW/'region_new'/method/seq
            if not (dest/'quality.json').exists():continue
            values,_=report.collect(seq,method,True)
            rows.append([method,*report.fields(values)])
            if seq.startswith('7scenes/'):
                check=same_pass(seq,dest)
                if check:residuals.append(dict(sequence=seq,method=method,domains=check))
        report.table(lines,['方法',*report.COLUMNS],rows)
    lines+=['## 同次前向的局部修正','',
           '比较同一前向、同一尺度下原粗深度与最终深度。两列均为选区中有 GT 像素的 AbsRel。','']
    rows=[]
    for result in residuals:
        a=result['domains']['selected']
        rows.append([result['sequence'],result['method'],str(a['samples']),f"{a['absrel_before_percent']:.4f}",
                     f"{a['absrel_after_percent']:.4f}",str(result['domains']['outside']['different_samples'])])
    report.table(lines,['片段','方法','有效点数','修正前 %','修正后 %','区外不同点数'],rows)
    (report.OUT/'newclip_residuals.json').write_text(json.dumps(residuals,indent=2)+'\n')
    (report.OUT/'newclip_results.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
