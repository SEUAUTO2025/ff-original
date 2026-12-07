"""Fixed CPU-only test of linear predictability of per-tile geometric utility."""
import argparse
import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from scipy.stats import rankdata

from uniform_region_oracle import BRANCH, load_branch, report, top_mask
from region_policy import Anchor, anchor_mismatch, sampled, spatial_variation, tile_mean
from score import cloud_metrics
from score_clip import backproject, centroids, sampled_pixels
from lingbot_map2.utils.load_fn import load_images


TRAIN = ('office','stairs','redkitchen')
TRANSFER = ('fire','pumpkin')
FRESH = ('chess','heads')
SPLITS = dict(office='paired1',stairs='heldout1',redkitchen='kitchen1',fire='region_new',
              pumpkin='region_new',chess='region_last',heads='region_last')
OUT = report.OUT
DESIGN = OUT / 'map_gain_ridge_design.json'
XY = ['x','y','x2','y2','xy'] + [f'tile_{i}' for i in range(48)]
OBS = ['red','green','blue','rgb_gradient','relative_log_z','log_z_std','log_z_gradient',
       'relative_log_conf','supported_geometry_mismatch','projective_support','projective_visibility']
NAMES = XY + OBS + ['rank_'+name for name in OBS]
MODELS = {'xy_map':(len(XY),'map_gain'),'full_map':(len(NAMES),'map_gain'),
          'full_depth':(len(NAMES),'depth_gain')}
SEED = 16321


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):
            h.update(chunk)
    return h.hexdigest()


def atomic(path, payload):
    content=payload if isinstance(payload,str) else json.dumps(payload,indent=2,allow_nan=False)+'\n'
    with NamedTemporaryFile('w',dir=path.parent,delete=False) as f:
        f.write(content)
        temp=Path(f.name)
    temp.replace(path)


def one_frame(rgb, z, confidence, pose, anchor):
    logz=z.clamp_min(1.e-6).log()
    logc=confidence.clamp_min(1.e-6).log()
    mean=tile_mean(logz)
    variance=(tile_mean(logz.square())-mean.square()).clamp_min(0)
    # The reference is a previous, sampled, coarse committed frame.
    delta,support=anchor_mismatch(rgb,z,pose,anchor,pixelwise=True)
    stats=torch.stack([*[tile_mean(v) for v in rgb],tile_mean(spatial_variation(rgb).mean(0)),
                       mean-logz.median(),variance.sqrt(),tile_mean(spatial_variation(logz)),
                       tile_mean(logc)-logc.median(),tile_mean(support*delta),tile_mean(support),
                       tile_mean((support>0).float())],dim=1).numpy().astype(np.float64)
    y,x=np.mgrid[0:6,0:8]
    y,x=(2*(y.ravel()+.5)/6-1),(2*(x.ravel()+.5)/8-1)
    xy=np.column_stack([x,y,x*x,y*y,x*y,np.eye(48)])
    return np.concatenate((xy,stats,(rankdata(stats,axis=0)-1)/47),axis=1)


@lru_cache(maxsize=7)
def features(scene):
    seq='7scenes/'+scene
    folder=report.RAW/SPLITS[scene]/BRANCH/seq
    meta=report.read(folder/'meta.json')
    manifest=report.BASE/'data'/seq/'manifest.json'
    paths=report.read(manifest)['images']
    poses=np.load(folder/'poses.npy')
    raw=np.asarray(meta['raw_ids']);writes=set(meta['commit_ids'])
    if raw.size!=256 or np.any(np.diff(raw)!=1) or poses.shape!=(len(raw),4,4):
        raise ValueError(f'Unexpected frame span in {scene}')
    provenance={'coarse_dir':str(folder),'manifest_sha256':digest(manifest),
                'coarse_meta_sha256':digest(folder/'meta.json'),'coarse_poses_sha256':digest(folder/'poses.npy'),
                'coarse_depth_sha256':digest(folder/'depth_samples.npz')}
    reached=[]; rows=[]; prior=[]; keys=[]
    with np.load(folder/'depth_samples.npz') as dense:
        for frame,z,k,c in zip(dense['ids'],dense['depth'],dense['intrinsics'],dense['confidence']):
            frame=int(frame);rgb=sampled(load_images([paths[frame]])[0,0])
            z=torch.from_numpy(z).float();pose=torch.from_numpy(poses[frame-raw[0]]).float()
            if frame in writes:
                keys.append(frame)
                anchor=Anchor(z,rgb,torch.from_numpy(k).float(),pose)
                continue
            if not keys or keys[-1]>=frame:
                raise ValueError('Causal reference unavailable')
            rows.append(one_frame(rgb,z,torch.from_numpy(c).float(),pose,anchor))
            prior.append(keys[-1]);reached.append(frame)
    matrix=np.stack(rows)
    if matrix.shape!=(len(reached),48,len(NAMES)) or not np.isfinite(matrix).all():
        raise ValueError(f'Unexpected features in {scene}')
    provenance.update(ordinary_ids=reached,archived_key_ids=keys,used_key_per_ordinary=prior)
    return np.asarray(reached),matrix,provenance


def fit():
    xs=[]; labels={name:[] for name in ('map_gain','depth_gain')}; weights=[]; inputs={}
    for scene in TRAIN:
        path=OUT/f'utility_tiles_{scene}.npz'
        ids,x,source=features(scene)
        with np.load(path) as utility:
            np.testing.assert_array_equal(utility['ids'],ids)
            for key in labels:
                y=np.asarray(utility[key],dtype=np.float64)
                if y.shape!=x.shape[:2] or not np.isfinite(y).all():raise ValueError(f'Unexpected {scene} {key}')
                y=y-y.mean(axis=1,keepdims=True)
                sd=y.std(axis=1,keepdims=True)
                y=np.divide(y,sd,out=np.zeros_like(y),where=sd>0)
                labels[key].append(y.ravel())
        xx=x.reshape(-1,x.shape[-1])
        xs.append(xx);weights.append(np.full(len(xx),1/len(xx)))
        inputs[scene]=dict(source,label_file=str(path),label_sha256=digest(path))
    xx=np.concatenate(xs)
    weight=np.concatenate(weights)*len(xx)/len(TRAIN)
    mean=np.average(xx,axis=0,weights=weight)
    sd=np.sqrt(np.average((xx-mean)**2,axis=0,weights=weight))
    sd[sd<1.e-12]=1
    xx=(xx-mean)/sd
    models={}
    for name,(n,output) in MODELS.items():
        y=np.concatenate(labels[output])
        intercept=float(np.average(y,weights=weight))
        x=xx[:,:n]
        gram=x.T@(x*weight[:,None])+np.eye(n)
        coef=np.linalg.solve(gram,x.T@(weight*(y-intercept)))
        models[name]=dict(target=output,feature_names=NAMES[:n],intercept=intercept,coefficients=coef.tolist())
    return dict(alpha=1,train_rooms=list(TRAIN),labels_per_model=len(xx),standardization_mean=mean.tolist(),
                standardization_std=sd.tolist(),models=models,sources=inputs,design_sha256=digest(DESIGN),
                script_sha256=digest(Path(__file__)))


def route(scene, model):
    ids,x,provenance=features(scene)
    standardized=(x-np.array(model['standardization_mean']))/np.array(model['standardization_std'])
    scores={}
    for name,params in model['models'].items():
        coef=np.asarray(params['coefficients'])
        scores[name]=standardized[:,:,:len(coef)]@coef+params['intercept']
    return ids,scores,provenance


def evaluate(scene,model):
    # Finish routing before opening fine outputs, ground truth or scales for evaluation.
    ids,score,source=route(scene,model)
    seq='7scenes/'+scene
    meta,_,_,gt=report.clip_data(seq)
    all_ids,index,truth,ordinary=report.depth_grid(seq)
    np.testing.assert_array_equal(ids,all_ids[ordinary])
    coarse=load_branch(seq,BRANCH,meta,gt,all_ids)
    fine=load_branch(seq,'native',meta,gt,all_ids)
    valid=np.isfinite(truth)&(truth>0)
    ref=report.reference_cloud(seq)
    x,y,_,_=sampled_pixels()
    tile=(np.arange(36)[:,None]//6)*8+np.arange(64)[None,:]//8
    base=[]; alt=[]; blocks=[]
    for j,i in enumerate(index):
        ok=valid[j]
        def points(branch):
            return backproject(x[ok],y[ok],branch['metric'][j][ok],coarse['ks'][j],coarse['aligned'][i])
        base.append(points(coarse));alt.append(points(fine));blocks.append(tile[ok])
    memo={}
    def f1(mask):
        key=mask.tobytes()
        if key not in memo:
            all_masks=np.zeros((len(all_ids),48),dtype=bool)
            all_masks[ordinary]=mask
            cloud=[np.where(all_masks[j,blocks[j],None],alt[j],base[j]) for j in range(len(index))]
            memo[key]=cloud_metrics(centroids(cloud),ref)['f1_05_percent']
        return memo[key]
    result=dict(data_source=source,ordinary_ids=ids.tolist(),metric='64-frame voxel F1@5cm, percentage',
                fine_meta_sha256=digest(report.RAW/SPLITS[scene]/'native'/seq/'meta.json'),
                fine_depth_sha256=digest(report.RAW/SPLITS[scene]/'native'/seq/'depth_samples.npz'),
                coarse_f1=f1(np.zeros((len(ids),48),dtype=bool)),budgets={})
    for budget in (2,5):
        rng=np.random.default_rng(SEED)
        shifts=rng.permutation(np.arange(1,len(ids)))[:4]
        random=[f1(top_mask(rng.random((len(ids),48)),budget)) for _ in shifts]
        group=dict(random_f1=float(np.mean(random)),random_repeats=random,shifts=shifts.tolist(),models={})
        result['budgets'][str(budget)]=group
        for name,values in score.items():
            mask=top_mask(values,budget)
            current=f1(mask)
            shuffled=[f1(np.roll(mask,-shift,axis=0)) for shift in shifts]
            group['models'][name]=dict(f1=current,adv_random_pp=current-np.mean(random),
                shuffle_f1=float(np.mean(shuffled)),shuffle_repeats=shuffled,adv_shuffle_pp=current-np.mean(shuffled),
                chosen_tiles=np.nonzero(mask)[1].reshape(-1,budget).tolist())
    return result


def save_report(results):
    lines=['# 区域价值的线性校准','',
           '在 office、stairs、redkitchen 上拟合带 L2 正则的线性回归。主干冻结。fire 与 pumpkin 用于迁移检查，chess 与 heads 是本轮独立确认片段。线上可用输入为当前 RGB、粗分辨率预测及最近一次归档的粗分辨率关键帧。','',
           '表内为同一粗位姿和内参下，替换普通帧部分原版深度后得到的稀疏地图 F1@5cm（%）。每帧从 48 块选 2 或 5 块。两种深度在评分时各自用关键帧对齐；实际购买局部深度的质量和速度需另行测量。每项随机基准和时间错位基准各取 4 次平均。','',
           '| 片段 | 块数 | 粗图 | 随机 | 位置→地图 | 全特征→深度 | 全特征→地图 | 地图模型−随机 | 地图模型−时间错位 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def row(label,records,b):
        vals=[]
        for r in records:
            q=r['budgets'][str(b)];m=q['models']
            vals.append([r['coarse_f1'],q['random_f1'],m['xy_map']['f1'],m['full_depth']['f1'],
                         m['full_map']['f1'],m['full_map']['adv_random_pp'],m['full_map']['adv_shuffle_pp']])
        return '| '+' | '.join([label,str(b),*[f'{v:.3f}' for v in np.mean(vals,axis=0)]])+' |'
    for scene in TRANSFER+FRESH:
        for b in (2,5):
            lines.append(row(scene,[results[scene]],b) if scene in results else f'| {scene} | {b} | — | — | — | — | — | — | — |')
    for label,rooms in [('迁移两段等权',TRANSFER),('独立确认两段等权',FRESH)]:
        if all(s in results for s in rooms):
            lines.extend(row(label,[results[s] for s in rooms],b) for b in (2,5))
    lines+=['','所有模型在三个训练房间上拟合后冻结。两种全特征回归只更换标签；位置模型使用坐标与固定块位编码。地图收益标签在训练时使用场景真值和原版输出，预测选区时只读粗分支和当前或更早的 RGB。详细的选择记录、随机/错位各次结果、系数和文件哈希与本报告同目录。','']
    atomic(OUT/'map_gain_ridge.md','\n'.join(lines))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-minutes',type=float,default=0)
    args=parser.parse_args()
    torch.set_num_threads(1)
    for s,split in SPLITS.items():report.CLIPS['7scenes/'+s]=split
    deadline=time.monotonic()+60*args.wait_minutes
    model=None; results={}
    while True:
        if model is None and all((OUT/f'utility_tiles_{s}.npz').is_file() for s in TRAIN):
            model=fit()
            atomic(OUT/'map_gain_ridge_model.json',model)
            print('Trained once on',TRAIN,'samples',model['labels_per_model'],flush=True)
        if model is not None:
            for s in TRANSFER+FRESH:
                docs=report.RAW/SPLITS[s]
                if s not in results and all((docs/m/'7scenes'/s/'meta.json').is_file() for m in (BRANCH,'native')):
                    results[s]=evaluate(s,model)
                    atomic(OUT/'map_gain_ridge_results.json',results)
                    save_report(results)
                    print(s,{b:r['models']['full_map']['adv_random_pp'] for b,r in results[s]['budgets'].items()},flush=True)
        if len(results)==len(TRANSFER+FRESH):return
        if time.monotonic()>=deadline:
            print('Pending', [s for s in TRAIN if not (OUT/f'utility_tiles_{s}.npz').exists()],
                  [s for s in TRANSFER+FRESH if s not in results],flush=True)
            return
        time.sleep(min(12,max(0,deadline-time.monotonic())))


if __name__=='__main__':
    main()
