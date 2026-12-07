"""Paired causal single-physical-block geometry scores. CPU only, no refit on a test arm."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/lingbot_block_geometry'
sys.path.insert(0, str(ROOT/'experiments/lingbot_motion_pilot'))
from data_geometry import (K_7SCENES_RGB, T_RGB_FROM_DEPTH, cover_transform,
                           GeometrySequence)
sys.path.insert(0, str(ROOT/'evaluation/lingbot2_vs_abot_20261130'))
from score import sim3

Y, X = np.mgrid[4:288:8, 4:512:8]
PIX = np.stack((X.ravel(), Y.ravel()), axis=1)
RAYS = np.column_stack((PIX, np.ones(len(PIX))))
EYE = np.eye(4)
CACHE_VERSION = 'v2'
SUMMARY_FIELDS = ('rotation_shift_deg', 'position_shift_m', 'gt_position_delta_m',
                  'gt_key_rot_delta_deg', 'depth_shift_pct', 'gt_depth_absrel_delta_pp',
                  'covis_delta_cm', 'covis_displacement_cm', 'covis_cm')


def json_read(p):
    return json.loads(p.read_text())


def table(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)
    Path(f.name).replace(path)


def measured_truth(meta):
    manifest = Path(meta['manifest'])
    if manifest.is_dir():
        manifest = manifest/'manifest.json'
    m = json_read(manifest)
    scene = meta['sequence']
    gt = np.load(m['gt']).astype(float)
    rgb = tuple(map(Path,m['images']))
    if scene.startswith('7scenes/'):
        gt = gt @ np.linalg.inv(T_RGB_FROM_DEPTH)
    elif scene.startswith('kitti/'):
        calib = rgb[0].parent.parent/'calib.txt'
        line = next(x for x in calib.read_text().splitlines() if x.startswith('P2:'))
        P = np.fromstring(line.partition(':')[2],sep=' ').reshape(3,4)
        tr = EYE.copy()
        tr[:3,3] = np.linalg.solve(P[:,:3],P[:,3])
        gt = gt @ np.linalg.inv(tr)
    return gt, rgb, manifest


def proper(poses):
    p = np.array(poses, dtype=float, copy=True)
    if not np.isfinite(p).all() or not np.allclose(p[:,3],EYE[3],atol=1e-5):
        raise ValueError('Invalid homogeneous camera pose')
    p[:,:3,:3] = Rotation.from_matrix(p[:,:3,:3]).as_matrix()
    return p


def aligned(poses, similarity):
    scale, rot, t = similarity
    p = proper(poses)
    p[:,:3,:3] = rot@p[:,:3,:3]
    p[:,:3,3] = scale*(p[:,:3,3]@rot.T)+t
    return p


def angle(mat):
    return np.degrees(Rotation.from_matrix(mat).magnitude())


def rel_error(previous, poses, gprev, gt):
    predicted = np.linalg.inv(previous)@poses
    target = np.linalg.inv(gprev)@gt
    diff = np.linalg.inv(target)@predicted
    return angle(diff[:,:3,:3]), np.linalg.norm(diff[:,:3,3],axis=1)


def reliable(depth, xy):
    # Use several registered sensor returns to reject depth edges and registration holes.
    u,v = np.rint(xy).astype(int).T
    h,w = depth.shape
    valid=(u>0)&(v>0)&(u<w-1)&(v<h-1)
    u,v=u.clip(1,w-2),v.clip(1,h-2)
    data=np.stack([depth[v+i,u+j] for i in (-1,0,1) for j in (-1,0,1)])
    hi=data.max(axis=0)
    lo=np.where(data>0,data,np.inf).min(axis=0)
    n=(data>0).sum(axis=0)
    valid &= (n>=3)&((hi-lo)<2*(.03+.015*hi))
    return valid, lo, hi


def build_correspondence(folder, ids, refids, rgb, gt, meta, manifest):
    """Current GT point projects to a compatible reference sensor surface and smooth interpolation cell."""
    dest=OUT/'gt_cache'/f'{folder.parent.name}_{folder.name}_{ids[0]}_{len(ids)}_{CACHE_VERSION}.npz'
    if dest.is_file():
        with np.load(dest,allow_pickle=False) as data:
            if (np.array_equal(ids,data['ids']) and np.array_equal(refids,data['refids'])
                    and str(data['manifest'])==str(manifest)):
                return data['depth'],data['uv'],data['mask']
    seq=GeometrySequence(meta['sequence'],rgb,gt,K_7SCENES_RGB,(480,640),len(rgb))
    K=cover_transform((480,640))@K_7SCENES_RGB
    rays=RAYS@np.linalg.inv(K).T
    d,uvs,masks=[],[],[]
    prev_id,prev=None,None
    for i,ref in zip(ids,refids):
        cur=seq.frame(i).depth
        if ref!=prev_id:
            prev=seq.frame(ref).depth
            prev_id=ref
        dep=cur[Y,X].flatten()
        tran=np.linalg.inv(gt[ref])@gt[i]
        xyz=((rays*dep[:,None])@tran[:3,:3].T)+tran[:3,3]
        z=xyz[:,2]
        pix=xyz@K.T
        uv=pix[:,:2]/np.maximum(z[:,None],1e-5)
        # 8px predicted grid interpolation only where all contributing GT samples
        # lie on the same, sensor-confirmed surface as the projected point.
        xy8=(uv-4)/8
        icell=np.floor(xy8).astype(np.int64)
        inside=np.all((icell>=0)&(icell<np.array([63,35])),axis=1)
        low=np.minimum(np.maximum(icell,0),[62,34])*8+4
        reliable0,_lo,_hi=reliable(cur,PIX)
        good=(dep>0)&(z>.02)&inside&reliable0
        tol=.03+.015*np.maximum(z,0)
        for xy in [uv,low,low+[8,0],low+[0,8],low+[8,8]]:
            ok,lo,hi=reliable(prev,xy)
            good &= ok & (z>=lo-tol)&(z<=hi+tol)
        d.append(dep);uvs.append(np.clip(uv,[-512,-288],[1024,576]).astype(np.float32));masks.append(good)
    d,uvs,masks=map(np.stack,(d,uvs,masks))
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,ids=ids,refids=refids,manifest=str(manifest),depth=d,uv=uvs,mask=masks)
    tmp.replace(dest)
    return d,uvs,masks


def load_dense(folder, anchors):
    with np.load(folder/'depth_samples.npz') as raw:
        ids=raw['ids']
        z=raw['depth']
        K=raw['intrinsics']
    assert z.shape==(len(ids),36,64) and K.shape==(len(ids),3,3)
    assert np.isfinite(z).all() and (z>0).all() and np.isfinite(K).all()
    by_id={int(i):(depth,ki) for i,depth,ki in zip(ids,z,K)}
    if 'depth' in anchors:
        by_id.update({int(i):(depth,ki) for i,depth,ki in zip(anchors['ids'],anchors['depth'],anchors['intrinsics'])})
    return by_id


def world(uv, depth, K, pose, scale):
    rays=np.column_stack((uv,np.ones(len(uv))))@np.linalg.inv(K).T
    return ((rays*(depth*scale)[:,None])@pose[:3,:3].T)+pose[:3,3]


def bilinear(z, xy):
    ij=np.floor(xy).astype(int)
    a,b=(xy-ij).T
    i,j=ij.T
    return (1-b)*((1-a)*z[j,i]+a*z[j,i+1])+b*((1-a)*z[j+1,i]+a*z[j+1,i+1])


def make_scene(native):
    m=json_read(native/'meta.json')
    gt,rgb,mp=measured_truth(m)
    ids=np.asarray(m['raw_ids'])
    keys=np.asarray(m['commit_ids'],dtype=int)
    assert np.array_equal(np.diff(ids),np.ones(len(ids)-1))
    with np.load(native/'anchors.npz') as data:
        a={k:data[k] for k in data.files}
    aid,ap=a['ids'],a['poses']
    assert len(aid)>=3 and np.max(aid)<ids[0] and min(aid)>=m['warmup_start']
    canon=np.load(native/'poses.npy')
    s,R,t=sim3(ap[:,:3,3],gt[aid,:3,3])
    assert s>0 and np.isfinite(s)
    sim=(s,R,t)
    pred=aligned(canon,sim)
    anchor_pose={int(i):p for i,p in zip(aid,aligned(ap,sim))}
    anchor_pose.update({int(i):pred[i-ids[0]] for i in keys})
    commits=np.sort(np.r_[aid,keys])
    idx=np.searchsorted(commits,ids)
    refids=commits[idx-1]
    recent=np.stack([anchor_pose[int(i)] for i in refids])
    scene=dict(gt=gt,ids=ids,keys=keys,a=a,refids=refids,recent=recent,canon=canon,idx=idx,
               sim=sim,pred=pred,meta=m)
    if m['sequence'].startswith('7scenes/'):
        scene['native_dense']=load_dense(native,a)
        scene['geometry']=build_correspondence(native,ids,refids,rgb,gt,m,mp)
    return scene


def ordinary_depth(z, K, i, j, ctx, dense, pose):
    depth,uv,mask=ctx['geometry']
    y=depth[j]
    valid=(y>0)
    if not valid.any():
        return {}
    z=z.flatten()
    nr,nK=ctx['native_dense'][i]; nr=nr.flatten()
    scale=ctx['sim'][0]
    nz=nr[valid]; zz=z[valid]; gt=y[valid]
    ab=100*np.mean(np.abs(scale*zz-gt)/gt)
    orig=100*np.mean(np.abs(scale*nz-gt)/gt)
    result=dict(depth_valid=int(valid.sum()),depth_shift_pct=100*np.mean(np.abs(zz-nz)/nz),
                gt_depth_absrel_pct=ab,gt_depth_absrel_delta_pp=ab-orig)
    good=mask[j]
    result['covis_points']=int(good.sum())
    if not good.any():
        return result
    ref_id=ctx['refids'][j]
    rz,rK=dense[ref_id]
    nref,nrK=ctx['native_dense'][ref_id]
    assert np.array_equal(rz,nref) and np.array_equal(rK,nrK)
    p=uv[j,good]; rpose=ctx['recent'][j]
    ref=world(p,bilinear(rz,(p-4)/8),rK,rpose,scale)
    current=world(PIX[good],z[good],K,pose,scale)
    ncur=world(PIX[good],nr[good],nK,ctx['pred'][j],scale)
    mag=lambda xx: np.linalg.norm(xx,axis=1).mean()*100
    result.update(covis_cm=mag(current-ref),covis_delta_cm=mag(current-ref)-mag(ncur-ref),
                  covis_displacement_cm=mag(current-ncur))
    return result


def evaluate(folder, ctx):
    meta=json_read(folder/'meta.json')
    for f in ('raw_ids','commit_ids','warmup_start','sequence'):
        assert ctx['meta'][f]==meta[f], (f,folder)
    ids,keys=ctx['ids'],ctx['keys']; gt=proper(ctx['gt'][ids])
    canon,pred=ctx['canon'],ctx['pred']
    is_key=np.isin(ids,keys)
    arm=np.load(folder/'poses.npy')
    with np.load(folder/'anchors.npz') as raw:
        anchors={k:raw[k] for k in raw.files}
    for field in ctx['a']:
        assert np.array_equal(anchors[field],ctx['a'][field]), (folder,field)
    assert np.array_equal(arm[is_key],canon[is_key]), f'Committed poses changed: {folder}'
    moved=aligned(arm,ctx['sim'])
    gt_err=np.linalg.norm(moved[:,:3,3]-gt[:,:3,3],axis=1)
    orig_err=np.linalg.norm(pred[:,:3,3]-gt[:,:3,3],axis=1)
    shift=np.linalg.norm(moved[:,:3,3]-pred[:,:3,3],axis=1)
    rr=angle(np.swapaxes(pred[:,:3,:3],1,2)@moved[:,:3,:3])
    kr,kt=rel_error(ctx['recent'],moved,ctx['gt'][ctx['refids']],gt)
    nr,nt=rel_error(ctx['recent'],pred,ctx['gt'][ctx['refids']],gt)
    rg,tg=rel_error(moved[:-1],moved[1:],gt[:-1],gt[1:])
    orig_rg,orig_tg=rel_error(pred[:-1],pred[1:],gt[:-1],gt[1:])
    dense=load_dense(folder,anchors) if 'geometry' in ctx else None
    if dense is not None:
        for k in keys:
            assert all(np.array_equal(a,b) for a,b in zip(dense[k],ctx['native_dense'][k])), (folder,k)
    policy=folder.parents[1].name
    block=0 if policy=='native' else int(policy[1:])
    rows=[]
    for j,i in enumerate(ids):
        r=dict(scene=meta['sequence'],policy=policy,block=block,raw_id=int(i),is_key=int(is_key[j]),
               age=int(i-ctx['refids'][j]),history_count=int(ctx['idx'][j]),reference_id=int(ctx['refids'][j]),
               rotation_shift_deg=rr[j],position_shift_m=shift[j],gt_position_m=gt_err[j],
               gt_position_delta_m=gt_err[j]-orig_err[j],gt_key_rot_deg=kr[j],gt_key_rot_delta_deg=kr[j]-nr[j],
               gt_key_trans_m=kt[j],gt_key_trans_delta_m=kt[j]-nt[j])
        if j:
            r.update(gt_rpe_rot_deg=rg[j-1],gt_rpe_trans_m=tg[j-1],
                     gt_rpe_rot_delta_deg=rg[j-1]-orig_rg[j-1],gt_rpe_trans_delta_m=tg[j-1]-orig_tg[j-1])
        if dense is not None:
            z,K=dense[i]
            r.update(ordinary_depth(z,K,i,j,ctx,dense,moved[j]))
        rows.append(r)
    rms=lambda e:float(np.sqrt(np.mean(e**2)))
    summary=dict(scene=meta['sequence'],start=int(ids[0]),policy=policy,block=block,n=len(rows),
                 ordinary=int(sum(~is_key)),anchor_scale=float(ctx['sim'][0]),anchor_count=len(anchors['ids']),
                 anchor_path_gt_m=float(np.linalg.norm(np.diff(ctx['gt'][anchors['ids'],:3,3],axis=0),axis=1).sum()),
                 fixed_anchor_ate_m=rms(gt_err),fixed_anchor_ate_delta_m=rms(gt_err)-rms(orig_err),
                 gt_rpe_rot_deg=rms(rg),gt_rpe_rot_delta_deg=rms(rg)-rms(orig_rg),
                 gt_rpe_trans_m=rms(tg),gt_rpe_trans_delta_m=rms(tg)-rms(orig_tg))
    for f in SUMMARY_FIELDS:
        vals=[r[f] for r in rows if not r['is_key'] and f in r]
        if vals:
            summary[f+'_median']=float(np.median(vals))
            summary[f+'_p90']=float(np.percentile(vals,90))
    return rows,summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    out=args.out
    all_rows=[];clips=[]
    root=out/'runs/clips'
    for meta in sorted((root/'native').glob('*/*/meta.json')):
        native=meta.parent
        candidates=sorted(x.parent for x in root.glob('*/'+str(native.relative_to(root/'native'))+'/meta.json'))
        ctx=make_scene(native)
        for arm in candidates:
            rows,s=evaluate(arm,ctx)
            all_rows.extend(rows);clips.append(s)
    if all_rows:
        table(out/'per_frame.csv',all_rows)
        table(out/'per_clip.csv',clips)
    print(f'{len(clips)} clip-arms; {len(all_rows)} frame rows',flush=True)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'score.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()
