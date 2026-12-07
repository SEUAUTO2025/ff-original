"""At equal four-frame baseline, measure cross-view consistency away from depth edges using native poses."""
from depth_observability import ROOT,OUT,uv,h,w
from pathlib import Path
import json
import numpy as np
import cv2

def gradient(a):
    a=np.log(np.maximum(a,1e-7));return (cv2.dilate(a,np.ones((3,3),np.uint8))-cv2.erode(a,np.ones((3,3),np.uint8)))

def main():
    rows={}
    for f in sorted((ROOT/'outputs/lingbot_block_geometry/runs/clips/native').glob('*/*/depth_samples.npz')):
        z=np.load(f);ds=z['depth'];ks=z['intrinsics'];poses=np.load(f.parent/'poses.npy');name=json.loads((f.parent/'meta.json').read_text())['sequence'];A=[]
        for j in range(4,len(ds)):
            i=j-4;T=np.linalg.solve(poses[i],poses[j]);xyz=(T[:3,:3]@np.linalg.solve(ks[j],uv))*ds[j].ravel()+T[:3,3:4];map_=(ks[i]@xyz)[:2]/xyz[2:];map_=(map_-4)/8;ok=(map_[0]>=1)&(map_[0]<w-2)&(map_[1]>=1)&(map_[1]<h-2)&(xyz[2]>0)
            maps=tuple(r.reshape(h,w).astype(np.float32) for r in map_);interp=lambda a:cv2.remap(a,*maps,cv2.INTER_LINEAR).ravel();old=interp(ds[i]);res=np.abs(old-xyz[2])/np.maximum(xyz[2],1e-7);g1=interp(gradient(ds[i]));g2=gradient(ds[j]).ravel();sm=ok&(g1<.10)&(g2<.10);edges=ok&((g1>.25)|(g2>.25));s0=ok&(g1<.10)
            if not (np.any(sm) and np.any(edges)):continue
            A.append([ok.mean(),sm.sum()/ok.sum(),res[ok].mean(),res[sm].mean(),res[edges].mean(),res[s0].mean()])
        rows[name]=dict(zip(['in_bounds','smooth_fraction','mean_error','smooth_error','edges_error','source_only_smooth_error'],np.mean(A,0).tolist()))
    (OUT/'depth_smooth.json').write_text(json.dumps({'definition':'Inverse consistency diagnostic with real native poses: project a current native depth point into the old camera, compare predicted z with bilinearly sampled old native depth. No z-buffer/fill. Compare only in-bounds points; smooth = <10% max log depth variation in both 3x3 neighborhoods; edges = >25% variation in at least one neighborhood. These criteria use current native depth for diagnostics only. All clips fixed lag4; per-frame means, native depth sampled at stride8.', 'rows':rows},indent=2))
    for n,r in rows.items():print(n,round(r['smooth_fraction'],2),*[round(100*r[k],2) for k in ('mean_error','smooth_error','edges_error')])
if __name__=='__main__':main()
