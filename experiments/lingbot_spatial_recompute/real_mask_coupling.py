"""Location choices with identical per-frame marginals, using real partial-network outputs."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from temporal_mask import OUT, body_steps, exact_steps, paired_bootstrap, sim3

def main():
    rows=[]
    for native_dir in sorted((OUT/'runs').glob('*/fast_region.native/*/*/meta.json')):
        folder=native_dir.parents[3]; scene=native_dir.parent.relative_to(folder/'fast_region.native')
        sources=[folder/f'sparse_recompute.streamfixed8s{i}_two_512'/scene for i in range(2)]
        if not all((p/'meta.json').exists() for p in sources):
            continue
        config=json.loads(native_dir.read_text());ids=np.array(config['raw_ids']);key=np.isin(ids,config['commit_ids'])
        native=np.load(native_dir.with_name('poses.npy'))
        allposes=[]
        for seed,p in enumerate(sources):
            m=json.loads((p/'meta.json').read_text()); stats=m['tracking_stats']
            assert all(config[k]==m[k] for k in ['raw_ids','commit_ids','warmup_start','sequence'])
            assert (stats['random_seed'],stats['selector'],stats['selected_patches'],stats['active_stage_starts'])==(seed,'streamfixed',72,[5,12])
            pred=np.load(p/'poses.npy')
            np.testing.assert_array_equal(pred[key],native[key]);allposes.append(pred)
        source=(OUT.parent/'lingbot2_internal_compute/inputs' if '_seq-' in str(scene) else OUT.parents[1]/'evaluation/lingbot2_vs_abot_20261130')
        gt=np.load(json.loads((source/'data'/scene/'manifest.json').read_text())['gt'])[ids]
        scale=sim3(native[:,:3,3],gt[:,:3,3])[0]
        results=exact_steps(np.asarray(allposes,dtype='float64'),{'GT':body_steps(gt,1.),'native':body_steps(native,scale)},scale)
        interval=np.cumsum(key,dtype=int)[:-1]
        for pair,mask in [('ordinary',~key[1:]&~key[:-1]),('boundary',key[1:]^key[:-1])]:
            if not mask.any():continue
            for (reference,metric),sq in results.items():
                same=(sq[:,0,0]+sq[:,1,1])/2
                swap=(sq[:,0,1]+sq[:,1,0])/2
                independent=(same+swap)/2
                mse,rms,ci,nblock=paired_bootstrap(np.stack((same,swap,independent),axis=-1)[mask],interval[mask],4000,291)
                if pair=='boundary':
                    np.testing.assert_allclose(same[mask],swap[mask],rtol=1.e-8,atol=1.e-10)
                rows.append(dict(group=folder.name,scene=str(scene),frames=len(ids),edges=int(mask.sum()),intervals=nblock,
                                 metric=metric,reference=reference,edge=pair,same=rms[0],switch=rms[1],independent=rms[2],ci=ci))
    dest=OUT/'temporal_mask'; dest.mkdir(exist_ok=True)
    content=['# 真实稀疏计算的等边际选区对照','',
        '两组真实网络输出分别使用种子 0 和 1。每帧两种布局都只补算 72/576 个图像位置，两段共享布局，每到下一次关键帧再抽样。离线组合相邻两帧，比较各用 50% 概率的同布局与换布局。每帧输出的边际分布完全一致。关键帧位姿逐位核验。组合分析不产生独立的 FPS。','',
        '| 片段 | 帧数 | 普通帧对 | 沿用旋转 RPE ° | 换区旋转 RPE ° | 换区减沿用（区间重采样 95%） |','|---|---:|---:|---:|---:|---:|']
    for row in rows:
        if (row['edge'], row['reference'],row['metric'])==('ordinary','GT','rotation_deg'):
            lo,hi=row['ci']
            content.append(f"| {row['group']} / {row['scene']} | {row['frames']} | {row['edges']} | {row['same']:.3f} | {row['switch']:.3f} | {row['switch']-row['same']:+.3f} [{lo:.3f}, {hi:.3f}] |")
    for name,data in [('real_coupling.json',json.dumps(rows,allow_nan=False,indent=2)),('real_coupling.md','\n'.join(content))]:
        with NamedTemporaryFile('w',dir=dest,delete=False) as f:
            f.write(data+'\n')
        Path(f.name).replace(dest/name)
    print('\n'.join(content),flush=True)

if __name__=='__main__':main()
