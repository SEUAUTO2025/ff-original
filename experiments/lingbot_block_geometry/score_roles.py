"""Paired role attribution for physical block 38, retaining the opposite token update."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from score_geometry import table

ARMS=('native','b01','b02','b38')
FIELDS=(('rotation_shift_deg','相对原版朝向偏移（°）'),('gt_key_rot_deg','相对共享关键帧的 GT 旋转误差（°）'),
        ('covis_cm','同一可见表面的两视角重建分歧（cm）'))


def main(out):
    groups=defaultdict(lambda:defaultdict(dict))
    for r in csv.DictReader((out/'per_frame.csv').open()):
        if r['policy'] in ARMS and not int(r['is_key']):
            groups[r['scene']][r['policy']][int(r['raw_id'])]=r
    rows=[]
    for scene,arms in sorted(groups.items()):
        if set(arms)!=set(ARMS):
            continue
        ids=sorted(arms['native'])
        energy={}
        for arm in ('b01','b02'):
            folder=out/'runs/clips'/arm/scene
            with np.load(folder/'role_checks.npz') as cert:
                assert np.array_equal(cert['ids'],ids), folder
                assert (cert['kept_max_abs']==0).all() and (cert['removed_residual_max_abs']==0).all(), folder
                power=cert['all_token_perturbation_rms']
                assert np.isfinite(power).all() and (power>0).all(), folder
                energy[arm]=float(np.median(power))
            sanity=json.loads((folder/'meta.json').read_text())['both_off_equals_whole_skip_raw_ids']
            assert len(set(sanity))>=3 and set(sanity)<=set(ids)
        
        assert all(ids==sorted(v) for v in arms.values())
        for f,name in FIELDS:
            if not arms['native'][ids[0]].get(f):continue
            a,b,c,d=[np.array([float(arms[arm][i][f]) for i in ids]) for arm in ARMS]
            rows.append(dict(scene=scene,metric=f,ordinary=len(ids),native=np.median(a),median_removed_special_rms=energy['b01'],
                             median_removed_patch_rms=energy['b02'],
                             remove_special_keep_patch=np.median(b),remove_patch_keep_special=np.median(c),whole_skip=np.median(d),
                             gain_keep_patch_vs_whole=np.median(d-b),gain_keep_special_vs_whole=np.median(d-c),
                             advantage_keep_patch_over_keep_special=np.median(c-b),
                             fraction_keep_patch_better=np.mean(c>b)))
    if not rows:return
    table(out/'paired_role_geometry.csv',rows)
    lines=['# 第38个物理 block 的特殊 token 和图像 patch 归因','',
           '在同一普通帧、相同原生历史和数值设置下，按 token 分类对第 38 个 block 的更新做干预。表格中“只保 patch”对应把 5 个特殊 token 的更新去掉（b01），“只保特殊”对应把 576 个图像 patch 的更新去掉（b02）。两者可以移除不同数量和能量的更新。全跳来自同一帧的单块实验。这里是在完整执行本块后改写输出的因果诊断；无法由角色份额推算节省的耗时。','']
    for f,name in FIELDS:
        section=[r for r in rows if r['metric']==f]
        if not section:continue
        lines.extend([f'## {name}','',
                     '前四列数值为每种设置的普通帧误差中位数，越低越好。后两列为同帧配对的“全跳误差减去只保一类更新后的误差”中位数，正值表示保留该类更新缓解了整块跳过造成的误差。','',
                     '| 片段 | 原版 | 只保 patch | 只保特殊 | 全跳 | 只保 patch 恢复 | 只保特殊恢复 |',
                     '|---|---:|---:|---:|---:|---:|---:|'])
        for r in section:
            lines.append('| '+r['scene']+' | '+' | '.join(f"{r[k]:.3f}" for k in
                         ('native','remove_special_keep_patch','remove_patch_keep_special','whole_skip',
                          'gain_keep_patch_vs_whole','gain_keep_special_vs_whole'))+' |')
        n=sum(r['advantage_keep_patch_over_keep_special']>0 for r in section)
        lines.append(f"\n同帧比较后，只保 patch 的误差在 {n}/{len(section)} 段更低。数值接近零的方向差不能单独证明实际质量差异。\n")
    (out/'role_geometry.md').write_text('\n'.join(lines)+'\n')
    print(f'role paired: {len({r["scene"] for r in rows})} scenes',flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
