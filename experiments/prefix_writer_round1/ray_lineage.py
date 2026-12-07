"""Does repeated transport erase independent observed rays while image/valid coverage stays high?"""
from depth_observability import ROOT,OUT,h,w,uv
from pathlib import Path
import csv,json
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.stats import spearmanr

def project(z,start_camera,old,new_camera,new):
    pts=np.linalg.solve(start_camera,uv)*z.ravel();tr=np.linalg.solve(new,old);target=tr[:3,:3]@pts+tr[:3,3:4];zz=target[2];xy=(new_camera@target)[:2]/np.maximum(zz,1e-6);xy=(xy-4)/8;ix,iy=np.floor(xy).astype(int);src=np.arange(h*w)
    group=[];depth=[];index=[]
    for ax,ay in ((0,0),(0,1),(1,0),(1,1)):
        x,y=ix+ax,iy+ay;weight=(1-np.abs(x-xy[0]))*(1-np.abs(y-xy[1]));ok=(x>=0)&(x<w)&(y>=0)&(y<h)&(zz>0)&(weight>.02);group.append(y[ok]*w+x[ok]);depth.append(zz[ok]);index.append(src[ok])
    flat=np.concatenate(group);distance=np.concatenate(depth);src=np.concatenate(index)
    if len(flat)==0:return z.copy(),np.full(h*w,-1),np.zeros(h*w,dtype=bool)
    order=np.lexsort((src,distance,flat));flat=flat[order];first=np.r_[True,flat[1:]!=flat[:-1]];chosen=np.full(h*w,-1);out=np.full(h*w,np.nan);chosen[flat[first]]=src[order[first]];out[flat[first]]=distance[order[first]];geo=chosen>=0;out=out.reshape(h,w);out=out[tuple(distance_transform_edt(~geo.reshape(h,w),return_distances=False,return_indices=True))];return out,chosen,geo

def main():
    rows=[]
    for f in sorted((ROOT/'outputs/lingbot_block_geometry/runs/clips/native').glob('*/*/depth_samples.npz')):
        pack=np.load(f);D=pack['depth'];K=pack['intrinsics'];P=np.load(f.parent/'poses.npy');name=json.loads((f.parent/'meta.json').read_text())['sequence']
        for step in (1,4):
            for first in range(0,len(D)-step*6,3):
                old=first;state=D[first];lineage=np.arange(h*w)
                for hop in range(1,7):
                    cur=first+hop*step;state,indices,geo=project(state,K[old],P[old],K[cur],P[cur]);newids=np.full(h*w,-1);newids[geo]=lineage[indices[geo]];lineage=newids;ok=newids>=0;supported=ok.sum()
                    direct,di,visible=project(D[first],K[first],P[first],K[cur],P[cur]);db=np.bincount(di[visible],minlength=h*w);deff=visible.sum()**2/(max(1.,db@db)*h*w);truth=D[cur];bins=np.bincount(newids[ok],minlength=h*w);unique=(bins>0).sum()/(h*w);effective=supported**2/(max(1.,bins@bins)*h*w);error=np.mean(abs(state/truth-1));direct_error=np.mean(abs(direct/truth-1));
                    rows.append(dict(seq=name,start=first,step=step,hop=hop,geo=float(geo.mean()),support=ok.mean(),unique=unique,effective=effective,direct_effective=deff,path_fraction=effective/max(deff,1e-7),crowding=1.-effective/max(ok.mean(),1e-6),dual=float(np.mean(ok&visible)),direct_error=direct_error,error=error,excess=error-direct_error,transport_delta=np.mean(abs(state/direct-1))));old=cur
    with (OUT/'ray_lineage.csv').open('w') as out:
        r=csv.DictWriter(out,list(rows[0]));r.writeheader();r.writerows(rows)
    # Within each trajectory and motion spacing, center ranks across independent starts at precisely the same hop.
    result={}
    for target in ('error','excess','transport_delta'):
        groups={}
        for n in sorted({r['seq'] for r in rows}):
            acc={k:[] for k in ('geo','support','unique','effective','crowding')}
            for step in (1,4):
                for hop in (2,3,4,5,6):
                    trials=[r for r in rows if r['seq']==n and r['hop']==hop and r['step']==step];yy=np.array([r[target] for r in trials]);
                    for k in acc:
                        x=np.array([r[k] for r in trials]);x=x if k=='crowding' else 1-x
                        if np.ptp(x)>0 and np.ptp(yy)>0:acc[k].append(spearmanr(x,yy).statistic)
            groups[n]={k:float(np.nanmean(v)) for k,v in acc.items()}
        result[target]={'per_scene':groups,'mean':{k:np.mean([v[k] for v in groups.values()]) for k in acc}}
    example={}
    for n in sorted({r['seq'] for r in rows}):
        a=[r for r in rows if r['seq']==n and r['hop']==4 and r['step']==4];example[n]={k:np.mean([r[k] for r in a]) for k in ('geo','support','unique','effective','direct_effective','path_fraction','error','direct_error','excess')}
    (OUT/'ray_lineage.json').write_text(json.dumps(dict(rows=len(rows),rank=result,lag16_after_four_steps=example,protocol='Native 36x64 source rays, known true native RGB camera poses. Repeated z-buffer and disocclusion fill vs one direct warp of the same original donor. The original donor ray IDs compose through the actual z-buffer winner. Filled pixel ancestry remains unknown even if its numeric depth is copied. Coverage is geometric image coverage; support is positive ancestor coverage. Effective fraction uses inverse Simpson concentration: (sum n_i)^2/(N sum n_i^2). Spearman calculated within each scene, fixed hop and raw interval before mean, so this disallows raw age or domain as predictors. No GT or GPU timing.'),indent=2));
    for a,b in result.items():print(a,{k:round(v,3) for k,v in b['mean'].items()})
    for n,r in example.items():print(n,round(r['geo'],2),round(r['support'],2),round(r['effective'],2),round(100*r['error'],1),round(100*r['direct_error'],1))
if __name__=='__main__':main()
