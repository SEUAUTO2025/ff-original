"""Exact paired GT scoring for the physical-block intervention subset, without a per-arm fit."""
import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'outputs/lingbot_block_interactions'
PREV = ROOT / 'outputs/lingbot_block_geometry/runs/clips/native'
sys.path.insert(0, str(HERE.parent / 'lingbot_block_geometry'))
import score_geometry as geo

METRICS = ('gt_key_rot_deg', 'gt_key_trans_m', 'gt_position_m', 'covis_cm', 'gt_depth_absrel_pct')
AUX = ('rotation_shift_deg', 'position_shift_m', 'depth_shift_pct', 'covis_displacement_cm')


def csv_atomic(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w') as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


class Scene:
    """The fixed RGB camera truth, native anchor alignment, evidence masks and native metrics."""
    def __init__(self, name, ids):
        folder = PREV/name
        ctx = geo.make_scene(folder)
        self.name = name
        self.split = ctx['meta']['group']
        self.ids = np.array(ids, dtype=int)
        idx = np.searchsorted(ctx['ids'], ids)
        assert np.array_equal(ctx['ids'][idx], ids) and not np.isin(ids,ctx['keys']).any(), name
        assert len(ids) == len(set(ids)) and np.all(np.diff(ids)>0)
        self.refids = ctx['refids'][idx]
        self.sim = ctx['sim']
        self.recent = ctx['recent'][idx]
        self.gt_ref = ctx['gt'][self.refids]
        self.gt = geo.proper(ctx['gt'][ids])
        self.native_poses = ctx['pred'][idx]
        if 'native_dense' in ctx:
            dep,uv,mask = ctx['geometry']
            self.target_depth = dep[idx].astype(np.float64)
            self.covis = mask[idx]
            self.target_depth_ok = self.target_depth>0
            self.native_z = np.stack([ctx['native_dense'][i][0] for i in ids])
            self.native_K = np.stack([ctx['native_dense'][i][1] for i in ids])
            self.native_xyz = self.xyz(self.native_z, self.native_K, self.native_poses)
            self.ref_xyz = np.zeros_like(self.native_xyz)
            for k,j in enumerate(idx):
                valid = self.covis[k]
                pix = uv[j,valid]
                red, rK = ctx['native_dense'][ctx['refids'][j]]
                if valid.any():
                    self.ref_xyz[k,valid] = geo.world(pix,geo.bilinear(red,(pix-4)/8),rK,ctx['recent'][j],self.sim[0])
            assert self.covis.any(axis=1).all() and self.target_depth_ok.any(axis=1).all(), name
        self.native = self.score(ctx['canon'][idx],getattr(self,'native_z',None),getattr(self,'native_K',None))

    def xyz(self,z,K,poses):
        rays = geo.RAYS[None] @ np.linalg.inv(K.astype(float)).transpose(0,2,1)
        points = z.reshape(len(z), -1, 1)*self.sim[0]*rays
        return points @ poses[:,:3,:3].transpose(0,2,1) + poses[:,None,:3,3]

    def score(self,poses,z=None,K=None):
        assert poses.shape==(len(self.ids),4,4)
        moved=geo.aligned(poses,self.sim)
        rot,trans=geo.rel_error(self.recent,moved,self.gt_ref,self.gt)
        result=dict(gt_key_rot_deg=rot,gt_key_trans_m=trans,
            gt_position_m=np.linalg.norm(moved[:,:3,3]-self.gt[:,:3,3],axis=1),
            rotation_shift_deg=geo.angle(self.native_poses[:,:3,:3].transpose(0,2,1)@moved[:,:3,:3]),
            position_shift_m=np.linalg.norm(moved[:,:3,3]-self.native_poses[:,:3,3],axis=1))
        if hasattr(self,'native_z'):
            assert z.shape==(len(self.ids),36,64) and K.shape==(len(self.ids),3,3)
            assert np.isfinite(z).all() and (z>0).all() and np.isfinite(K).all()
            zz=z.reshape(len(z),-1).astype(float); gt=self.target_depth
            absrel=np.abs(zz*self.sim[0]-gt)/np.where(gt>0,gt,1.)
            result['gt_depth_absrel_pct']=100*np.mean(absrel,where=self.target_depth_ok,axis=1)
            native_z=self.native_z.reshape(len(z),-1)
            result['depth_shift_pct']=100*np.mean(abs(zz-native_z)/native_z,where=self.target_depth_ok,axis=1)
            xyz=self.xyz(z,K,moved)
            result['covis_cm']=100*np.mean(np.linalg.norm(xyz-self.ref_xyz,axis=2),axis=1,where=self.covis)
            result['covis_displacement_cm']=100*np.mean(np.linalg.norm(xyz-self.native_xyz,axis=2),axis=1,where=self.covis)
        assert all(np.isfinite(v).all() for v in result.values())
        return result


def row_pack(scene,group,arm,blocks,metrics):
    info=dict(split=scene.split,scene=scene.name,group=group,arm=arm,blocks=json.dumps(list(blocks),separators=(',',':')))
    summary=dict(**info,n=len(scene.ids))
    vectors = dict(metrics)
    for k in METRICS:
        if k in metrics:
            vectors[k+'_delta'] = metrics[k]-scene.native[k]
    for k,v in vectors.items():
        summary[k]=float(np.mean(v))
    summary['fixed_anchor_rmse_m']=float(np.sqrt(np.mean(vectors['gt_position_m']**2)))
    summary['fixed_anchor_rmse_delta_m']=summary['fixed_anchor_rmse_m']-float(np.sqrt(np.mean(scene.native['gt_position_m']**2)))
    summary['raw_ids']=','.join(map(str,scene.ids))
    return summary, vectors


def load_npz(file):
    with np.load(file,allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


class Study:
    def __init__(self):
        self.scenes={}
        self.records={}
        self.seen={}

    def update(self, out):
        files=sorted((out/'runs').glob('*/*/*/*.npz'))
        changed=False
        for file in files:
            group,ds,name,arm=file.relative_to(out/'runs').parts
            if group not in ('single','pair','multi','screen','combo') or arm.startswith('.'):
                continue
            arm=Path(arm).stem
            if '.tmp' in arm:
                continue
            signature=(file.stat().st_mtime_ns,file.stat().st_size)
            if self.seen.get(file)==signature:
                continue
            data=load_npz(file)
            key=f'{ds}/{name}'
            if key not in self.scenes:
                scene=self.scenes[key]=Scene(key,data['ids'])
                self.records[key,'native','native']=row_pack(scene,'native','native',[],scene.native)
            scene=self.scenes[key]
            assert np.array_equal(scene.ids,data['ids']), (file,scene.ids,data['ids'])
            blocks=tuple(map(int,data['blocks']))
            assert blocks==tuple(sorted(set(blocks))) and all(1<=b<=48 for b in blocks)
            metrics=scene.score(data['poses'],data.get('depth'),data.get('intrinsics'))
            self.records[key,group,arm]=row_pack(scene,group,arm,blocks,metrics)
            self.seen[file]=signature
            changed=True
        if changed:
            rows=[r for r,_ in self.records.values()]
            rows.sort(key=lambda r:(r['split'],r['scene'],r['group'],r['arm']))
            csv_atomic(out/'per_clip.csv',rows)
            residuals=[]
            self.single_lookup={}
            for (key,group,arm),(r,vec) in self.records.items():
                blocks=tuple(json.loads(r['blocks']))
                if len(blocks)==1:
                    self.single_lookup[key,blocks[0]]=vec
            for (key,group,arm),(r,vec) in self.records.items():
                blocks=tuple(json.loads(r['blocks']))
                if len(blocks)<2 or any((key,b) not in self.single_lookup for b in blocks):
                    continue
                item={k:r[k] for k in ('scene','split','group','arm','blocks','n')}
                for k in METRICS:
                    if k not in vec:
                        continue
                    d=k+'_delta'
                    pred=sum(self.single_lookup[key,b][d] for b in blocks)
                    residual=vec[d]-pred
                    item[k+'_actual_delta']=float(vec[d].mean())
                    item[k+'_additive_delta']=float(pred.mean())
                    item[k+'_interaction']=float(residual.mean())
                    item[k+'_interaction_median']=float(np.median(residual))
                residuals.append(item)
            csv_atomic(out/'interactions.csv',residuals)
            print(f'{len(self.records)} clip conditions scored, {len(residuals)} matched combination cells',flush=True)
        return changed

    def detail(self,out):
        keys=list(self.records)
        if not keys: return
        rows=[]
        for key,grp,arm in sorted(keys):
            scene=self.scenes[key]
            summary,vec=self.records[key,grp,arm]
            for i,raw in enumerate(scene.ids):
                row=dict(scene=key,split=scene.split,group=grp,arm=arm,blocks=summary['blocks'],raw_id=raw,reference_id=scene.refids[i])
                row.update({k:float(v[i]) for k,v in vec.items()})
                rows.append(row)
        csv_atomic(out/'per_frame.csv',rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--watch',action='store_true')
    p.add_argument('--interval',type=int,default=8)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    study=Study()
    loops=0
    while True:
        changed=study.update(a.out)
        if not a.watch or (a.out/'score_stop').exists():
            study.detail(a.out)
            break
        if changed and loops%8==0:
            study.detail(a.out)
        loops+=1
        time.sleep(a.interval)


if __name__=='__main__':
    main()
