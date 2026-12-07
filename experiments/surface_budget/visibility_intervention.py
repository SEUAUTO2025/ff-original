"""Stratify paired fast-frame errors by physical visibility in the extra key4 anchor."""
import json

import numpy as np

from geometry_labels import X, Y, visibility
from score_common import OUT, load_gt, open_sequence, raster, read


NAMES = ['matching', 'quarter_memory', 'key4']
REGIONS = ['seen', 'invisible', 'unknown']


def split(scene, start, gt):
    seq = open_sequence('7scenes/' + scene)
    ids = gt['ids']
    phase = (ids - start) % 8
    refs = {}
    labels = np.zeros(gt['mask'].shape, dtype=np.uint8)
    for index in np.flatnonzero((phase >= 4) & (phase <= 6)):
        rid = ids[index] - (phase[index] - 3)
        if rid not in refs:
            refs[rid] = seq.frame(rid)
        ref = refs[rid]
        depth = gt['depth'][index]
        uv = np.stack((X, Y, np.ones_like(X)), axis=-1)
        xyz = (uv @ np.linalg.inv(gt['K'][index]).T) * depth[..., None]
        new = gt['mask'][index] == 2
        seen, off, occluded = visibility(xyz, new, ref.K, np.linalg.inv(ref.c2w) @ gt['c2w'][index], ref.depth)
        assert not np.any(seen & (off | occluded))
        labels[index] = np.where(seen, 1, np.where(off | occluded, 2, np.where(new, 3, 0)))
        assert np.array_equal(labels[index] > 0, new)
    return seq, phase, labels


def counts(mask, supports, hits):
    result = {'n': int(mask.sum())}
    for name in NAMES:
        result[name] = dict(support=int((supports[name] & mask).sum()), hits=int((hits[name] & mask).sum()))
    for name in NAMES[:2]:
        result['key4_vs_' + name] = dict(
            gained=int((mask & hits['key4'] & ~hits[name]).sum()), lost=int((mask & ~hits['key4'] & hits[name]).sum()),
            net=result['key4']['hits'] - result[name]['hits'])
    return result


def main():
    rows = []
    for c in json.loads((OUT/'geometry/selection.json').read_text())['chosen']:
        scene, start = c['scene'], c['start']
        gt = load_gt(scene, start)
        seq, phase, label = split(scene, start, gt)
        for model in ('ling', 'abot'):
            folder = OUT/model/f'{scene}_{start}'
            data = {name: read(folder/(name+'.npz')) for name in NAMES}
            native = read(folder/'full.npz')
            warm = raster(native['warm_z'])
            warmgt = seq.frame(int(native['warm_id'])).depth[Y, X]
            valid = np.isfinite(warm) & (warm > 0) & (warmgt > 0)
            scale = float(np.median(warmgt[valid]/warm[valid]))
            keys = data['key4']['native_key']
            np.testing.assert_array_equal(keys, (phase == 3) | (phase == 7))
            shared = ~keys
            supports, hits = {}, {}
            for name, d in data.items():
                np.testing.assert_array_equal(d['ids'], gt['ids'])
                shared &= d['tracked'].astype(bool)
                z = raster(d['z']) * scale
                supports[name] = np.isfinite(z) & (z > 0) & (raster(d['conf']) > 0)
                hits[name] = supports[name] & (np.abs(z-gt['depth']) <= .05)
            before = shared & (phase < 3)
            after = shared & (phase >= 4) & (phase <= 6)
            np.testing.assert_array_equal(data['key4']['anchor_ids'][after], gt['ids'][after]-(phase[after]-3))
            common_new = gt['mask'] == 2
            subsets = {name: counts((label == i) & after[:,None,None], supports, hits) for i, name in enumerate(REGIONS, 1)}
            subsets['post_all'] = counts(common_new & after[:,None,None], supports, hits)
            subsets['before'] = counts(common_new & before[:,None,None], supports, hits)
            assert sum(subsets[name]['n'] for name in REGIONS) == subsets['post_all']['n']
            rows.append(dict(model=model, scene=scene, pre_frames=int(before.sum()), post_frames=int(after.sum()), strata=subsets))
    dest = OUT/'visibility_intervention'
    dest.mkdir(exist_ok=True)
    (dest/'counts.json').write_text(json.dumps(rows, indent=2)+'\n')
    lines = ['# 插入关键帧以后，哪些新表面变准了？', '',
             '地面真值只用于离线分组。三段 7Scenes，原 key8 的所有过往计划关键帧都确定未见的射线作母集。每周期额外关键帧之后的三帧中，仅保留三种策略都确实匹配成功的帧。先用 GT 位姿和注册深度判断，该射线对应的表面在新增关键帧中是可见、遮挡或视野外、还是未知。模型各自使用同一原版预热帧的固定尺度。命中是有支持且相机深度误差不超过 5 cm。', '',
             '|模型|片段|新关键帧可见性|射线数|每8帧匹配命中 / 支持|局部缓存命中 / 支持|每4帧匹配命中 / 支持|净增命中 vs 每8帧|净增命中 vs 缓存|',
             '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        for region in REGIONS + ['post_all','before']:
            v = row['strata'][region]
            cells = [f"{v[n]['hits']} / {v[n]['support']}" for n in NAMES]
            names = {'seen':'确定可见','invisible':'确定遮挡或视野外','unknown':'未知','post_all':'插入后合计','before':'插入前对照'}
            lines.append('| '+' | '.join([row['model'],row['scene'],names[region],str(v['n']),*cells,str(v['key4_vs_matching']['net']),str(v['key4_vs_quarter_memory']['net'])])+' |')
    rates = ['## 三段汇总', '',
             '按射线汇总突出有较多新面的 Pumpkin。场景等权结果另列，帮助判断现象是否由单个片段决定。单元格为相机深度在 5 cm 内且有支持的比例。', '',
             '| 模型 | 新关键帧的可见性 | 射线数 | 每8帧匹配 | 局部缓存 | 每4帧匹配 | 场景等权 局部缓存 → 每4帧匹配 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for model in ['ling','abot']:
        rs = [r for r in rows if r['model']==model]
        for region in REGIONS+['post_all','before']:
            vs = [r['strata'][region] for r in rs]
            n = sum(v['n'] for v in vs)
            pooled = [sum(v[m]['hits'] for v in vs)*100/n for m in NAMES]
            scene_avg = [np.mean([v[m]['hits']/v['n'] for v in vs])*100 for m in NAMES]
            rates.append(f"| {model} | {names[region]} | {n} | {pooled[0]:.2f}% | {pooled[1]:.2f}% | {pooled[2]:.2f}% | {scene_avg[1]:.2f}% → {scene_avg[2]:.2f}% |")
            print(model, region, sum(v['n'] for v in vs), *(sum(v[n]['hits'] for v in vs) for n in NAMES), *(sum(v[n]['support'] for v in vs) for n in NAMES),[v['key4_vs_quarter_memory']['net'] for v in vs])
    (dest/'summary.md').write_text('\n'.join([*lines[:4], *rates, '', '## 逐片段计数', '', *lines[4:]])+'\n')


if __name__=='__main__':
    main()
