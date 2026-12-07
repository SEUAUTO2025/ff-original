"""One CPU scorer and export path for both models; GT is never passed to inference."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def dump(path, obj):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n'); tmp.replace(path)


def sim3(x, y, scale=True):
    x,y = np.asarray(x,dtype='float64'),np.asarray(y,dtype='float64')
    mx,my=x.mean(0),y.mean(0); a,b=x-mx,y-my
    u,d,vt=np.linalg.svd(b.T@a/len(x)); signs=np.ones(3)
    if np.linalg.det(u@vt)<0: signs[-1]=-1
    R=(u*signs)@vt
    var=np.mean(np.sum(a*a,axis=1))
    if var<1e-15: raise ValueError('Degenerate alignment')
    s=float(np.sum(d*signs)/var) if scale else 1.
    return s,R,my-s*R@mx


def transform(p, s, R, t): return s*np.asarray(p)@R.T+t


def pose_score(pred, gt):
    p=np.array(pred,dtype='float64',copy=True); g=np.array(gt,dtype='float64',copy=True)
    assert p.shape==g.shape and np.isfinite(p).all()
    for v in (p,g):
        v[:,:3,:3]=Rotation.from_quat(Rotation.from_matrix(v[:,:3,:3]).as_quat()).as_matrix()
    s,R,t=sim3(p[:,:3,3],g[:,:3,3])
    p[:,:3,3]=transform(p[:,:3,3],s,R,t); p[:,:3,:3]=R@p[:,:3,:3]
    ae=np.linalg.norm(p[:,:3,3]-g[:,:3,3],axis=1)
    pr=np.linalg.inv(p[:-1])@p[1:]; gr=np.linalg.inv(g[:-1])@g[1:]
    err=np.linalg.inv(gr)@pr
    tr=np.linalg.norm(err[:,:3,3],axis=1)
    rr=np.degrees(Rotation.from_matrix(err[:,:3,:3]).magnitude())
    metrics=dict(ate_m=float(np.sqrt(np.mean(ae**2))),
                 rpe_translation_m=float(np.sqrt(np.mean(tr**2))),
                 rpe_rotation_deg=float(np.sqrt(np.mean(rr**2))))
    return metrics,p,(s,R,t),ae,tr,rr


def save_tum(path,p):
    # Actual standard TUM order: timestamp tx ty tz qx qy qz qw (not old export wxyz).
    q=Rotation.from_matrix(p[:,:3,:3]).as_quat()
    np.savetxt(path,np.c_[np.arange(len(p)),p[:,:3,3],q],fmt='%.9f')


def ply(path, xyz, rgb):
    a=np.empty(len(xyz),dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')])
    for j,k in enumerate(['x','y','z']): a[k]=xyz[:,j]
    for j,k in enumerate(['red','green','blue']): a[k]=np.clip(rgb[:,j],0,255).astype('uint8')
    header=f'ply\nformat binary_little_endian 1.0\nelement vertex {len(a)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n'
    with path.open('wb') as f: f.write(header.encode()); a.tofile(f)


def voxel(x,c,size=4/512):
    keys=np.floor(x/size).astype('int64')
    _,inv=np.unique(keys,axis=0,return_inverse=True)
    n=np.bincount(inv)
    pos=np.column_stack([np.bincount(inv,weights=x[:,j])/n for j in range(3)])
    col=np.column_stack([np.bincount(inv,weights=c[:,j])/n for j in range(3)])
    return pos,col


def cloud_metrics(p,g):
    d1=cKDTree(g).query(p,workers=4)[0]; d2=cKDTree(p).query(g,workers=4)[0]
    out=dict(accuracy_m=float(d1.mean()),completeness_m=float(d2.mean()),
             cd_m=float((d1.mean()+d2.mean())/2))
    for threshold,label in [(.05,'05'),(.25,'25')]:
        precision=float(np.mean(d1<threshold)); recall=float(np.mean(d2<threshold))
        out[f'precision_{label}_percent']=100*precision
        out[f'recall_{label}_percent']=100*recall
        out[f'f1_{label}_percent']=100*2*precision*recall/max(precision+recall,1e-15)
    return out


def icp(p,g):
    tree=cKDTree(g); rotation=np.eye(3); translation=np.zeros(3)
    # Deterministic fit subsample; final distances still use every voxel centroid.
    selected=p[::max(1,int(np.ceil(len(p)/100000)))]
    for _ in range(20):
        current=selected@rotation.T+translation
        distance,ids=tree.query(current,workers=4)
        good=distance<.1
        if good.sum()<6: break
        _,r,t=sim3(current[good],g[ids[good]],scale=False)
        rotation=r@rotation; translation=r@translation+t
        if np.linalg.norm(t)<1e-6 and np.linalg.norm(r-np.eye(3))<1e-6: break
    return p@rotation.T+translation,rotation,translation


def registered_depth(path):
    # Vectorized equivalent of ABot's published 7Scenes Kinect depth-to-RGB preparation.
    d=np.asarray(Image.open(path),dtype='float64')/1000
    y,x=np.mgrid[:480,:640]; valid=(d>0)&(d<100)&(d!=65.535)
    z=d[valid]
    xyz=np.stack([(x[valid]+.5-320)*z/585,(y[valid]+.5-240)*z/585,z],axis=1)
    T=np.array([[.9999651801256764,.0026765126468950343,-.00790410123130009,-.025558943178152542],
                [-.00274093112813167,.9999630280302759,-.008150452077801329,.00010109636268061706],
                [.007881994213044533,.008171832877189063,.9999355455801403,.002031832172948704]])
    xyz=xyz@T[:,:3].T+T[:,3]
    uv=np.rint(xyz[:,:2]/xyz[:,2:]*525+[320,240]).astype('int64')
    ok=(xyz[:,2]>0)&(uv[:,0]>=0)&(uv[:,0]<640)&(uv[:,1]>=0)&(uv[:,1]<480)
    out=np.full(480*640,np.inf)
    np.minimum.at(out,uv[ok,1]*640+uv[ok,0],xyz[ok,2])
    out[~np.isfinite(out)]=0
    # Match reference uint16 millimetre quantization, then its 10m validity bound.
    out=np.floor(out*1000).astype('uint16').astype('float64')/1000
    out[(out<.001)|(out>10)]=0
    return out.reshape(480,640)


def dense_score(out,m,poses,gt,alignment):
    predicted,truth,colors=[],[],[]
    expected=list(range(0,len(poses),5))
    files=sorted((out/'dense').glob('*.npz'))
    assert [int(f.stem) for f in files]==expected
    for f in files:
        a=np.load(f); i=int(f.stem); x,y=a['x'],a['y']; local=a['local_points']
        rgb_path=Path(m['images'][i]); depth_path=rgb_path.with_name(rgb_path.name.replace('.color.png','.depth.png'))
        dep=registered_depth(depth_path)[y,x]
        good=dep>0
        assert np.isfinite(local).all() and (local[good,2]>0).all(), 'Invalid predicted local points'
        if good.sum()<32: raise ValueError(f'Insufficient dense correspondences {f}')
        g=np.stack([(x-320)*dep/525,(y-240)*dep/525,dep],axis=1)
        predicted.append(local[good]@poses[i,:3,:3].T+poses[i,:3,3])
        truth.append(g[good]@gt[i,:3,:3].T+gt[i,:3,3])
        colors.append(np.asarray(Image.open(rgb_path).convert('RGB'))[y[good],x[good]])
    raw=np.concatenate(predicted).astype('float64'); target=np.concatenate(truth); color=np.concatenate(colors)
    pose_aligned=transform(raw,*alignment)
    pv,pc=voxel(pose_aligned,color); gv,gc=voxel(target,color)
    pose_metrics=cloud_metrics(pv,gv)
    geom_alignment=sim3(raw,target)
    geom=transform(raw,*geom_alignment); qv,qc=voxel(geom,color)
    aligned,r,t=icp(qv,gv)
    metrics=cloud_metrics(aligned,gv)
    ply(out/'cloud_pose_aligned.ply',pv,pc)
    ply(out/'cloud_geometry_icp_aligned.ply',aligned,qc)
    ply(out/'cloud_gt.ply',gv,gc)
    # Raw points retain the model's scene scale; use uniform index sampling for an editable export.
    step=max(1,int(np.ceil(len(raw)/500000)))
    ply(out/'cloud_raw.ply',raw[::step],color[::step])
    dump(out/'dense_alignment.json',dict(geometry_sim3={'scale':geom_alignment[0],
        'rotation':geom_alignment[1].tolist(),'translation':geom_alignment[2].tolist()},
        icp_rotation=r.tolist(),icp_translation=t.tolist()))
    # Matching GT coordinate system, fixed camera and limits for future PPT comparison.
    bounds=np.quantile(gv,[.005,.995],axis=0)
    margin=.08*np.maximum(bounds[1]-bounds[0],.1)
    bounds[0]-=margin;bounds[1]+=margin
    for label,xyz,rgb in [('prediction',aligned,qc),('gt',gv,gc)]:
        visible=np.all((xyz>=bounds[0])&(xyz<=bounds[1]),axis=1)
        view=xyz[visible][:,[0,2,1]]*np.array([1,1,-1]); c=rgb[visible]
        step=max(1,int(np.ceil(len(view)/90000)))
        fig=plt.figure(figsize=(12,6))
        for panel,angle in enumerate([-90,-65],1):
            ax=fig.add_subplot(1,2,panel,projection='3d')
            ax.scatter(*view[::step].T,c=np.clip(c[::step]/255,0,1),s=.6,depthshade=False,rasterized=True)
            ax.set(xlim=bounds[:,0],ylim=bounds[:,2],zlim=-bounds[::-1,1])
            ax.view_init(elev=12,azim=angle);ax.set_box_aspect(np.maximum((bounds[1]-bounds[0])[[0,2,1]],.1))
            ax.set_axis_off()
        fig.suptitle(f'{m["scene"]} | {label} | geometry Sim(3)+ICP',fontsize=15)
        fig.text(.5,.03,'Shared GT display bounds; metrics and PLY exports use untrimmed clouds.',ha='center',fontsize=9,color='#666666')
        fig.savefig(out/f'cloud_{label}.png',dpi=300,bbox_inches='tight'); plt.close(fig)
    return dict(geometry_sim3_icp=metrics,trajectory_sim3_only=pose_metrics,
                correspondences=len(raw),prediction_voxels=len(qv),gt_voxels=len(gv),sampled_frames=len(files))


def score(manifest,output):
    m=json.loads(manifest.read_text()); inference=json.loads((output/'inference.json').read_text())
    if inference.get('speed_only'): raise ValueError('Cannot score partial efficiency run')
    pred=np.load(output/'poses_raw.npy'); gt=np.load(m['gt'])
    metrics,aligned,alignment,ae,tr,rr=pose_score(pred,gt)
    np.save(output/'poses_aligned.npy',aligned); np.save(output/'poses_gt.npy',gt)
    save_tum(output/'trajectory_raw.tum',pred); save_tum(output/'trajectory_aligned.tum',aligned)
    save_tum(output/'trajectory_gt.tum',gt)
    np.savez(output/'pose_errors.npz',ate=ae,rpe_translation=tr,rpe_rotation_deg=rr)
    dump(output/'pose_alignment.json',dict(scale=alignment[0],rotation=alignment[1].tolist(),translation=alignment[2].tolist()))
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    axes[0].plot(gt[:,0,3],gt[:,2,3],color='black',label='GT'); axes[0].plot(aligned[:,0,3],aligned[:,2,3],label=inference['model'])
    axes[0].set(xlabel='X (m)',ylabel='Z (m)',title=f'{m["dataset"]} {m["scene"]}'); axes[0].axis('equal');axes[0].legend()
    axes[1].plot(ae); axes[1].set(xlabel='Frame',ylabel='Position error (m)',title=f'ATE RMSE {metrics["ate_m"]:.4f} m')
    for suffix in ['png','svg']: fig.savefig(output/f'trajectory.{suffix}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    report=dict(status='complete',model=inference['model'],dataset=m['dataset'],scene=m['scene'],frames=len(pred),pose=metrics)
    if m['dataset']=='7scenes': report['dense']=dense_score(output,m,pred,gt,alignment)
    dump(output/'metrics.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();score(a.manifest,a.output)
