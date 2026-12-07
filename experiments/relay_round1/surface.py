"""Offline probe of points versus finite, depth-connected source surfaces at fixed camera motion."""
import argparse,ast,ctypes as C,json,time
from PIL import Image
from pathlib import Path
import cv2,numpy as np
from shared import Video,Anchor,trace,OUT,ROOT,CASES,save
LIB=C.CDLL(str(Path(__file__).with_name('surface.so')))
P=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS')
LIB.surface.argtypes=[P,P,C.c_int,C.c_int,C.c_int,C.c_int,C.c_int,C.c_int,C.c_float,P,P,P];LIB.surface.restype=None
# Import the exact registered-depth routine without the optional plotting/GUI dependencies.
score_source=(ROOT/'evaluation/lingbot2_vs_abot_20261130/score.py').read_text()
node=next(f for f in ast.parse(score_source).body if isinstance(f,ast.FunctionDef) and f.name=='registered_depth')
context=dict(np=np,Image=Image)
exec(compile(ast.Module([node],type_ignores=[]),'registered_depth','exec'),context)
registered_depth=context['registered_depth']
H,W=288,512
def grids(D,K):
    ans={}
    for step in (1,8):
        off=step//2
        y,x=np.mgrid[off:H:step,off:W:step];uv=np.stack([x,y],axis=-1)
        zs=cv2.resize(D,(W//step,H//step),interpolation=cv2.INTER_LINEAR).astype('f')
        ans[step]=(np.dstack(((uv-K[:2,2])/K.diagonal()[:2]*zs[:,:,None],zs)).astype('f'),zs)
    return ans
def render(grid,K,T,s,edge=1.):
    xyz,z=grid[s];pc=xyz@T[:3,:3].T+T[:3,3]
    corr=np.maximum(pc[:,:,2:],1.e-8);v=np.dstack([pc[:,:,:2]/corr*K.diagonal()[:2]+K[:2,2],pc[:,:,2]]).astype('f')
    outputs=[np.zeros((H,W),'f') for _ in range(3)]
    LIB.surface(v,z,*z.shape,H,W,s,int(s==1),edge,*outputs)
    return outputs
def photoguard(old,cur,z,u,v):
    warp=cv2.remap(old,u,v,cv2.INTER_LINEAR).astype('f');target=cur.astype('f')
    err=abs(warp-target)
    return (z>0)&(err<=20)&(cv2.blur(np.minimum(err,55),(3,3))<=16)
def errors(d,tar,keep):
    good=keep&(tar>0)&(d>0)&np.isfinite(tar)
    if good.sum()<8:return (int(good.sum()),np.nan,np.nan,np.nan)
    rel=(d[good]-tar[good])/tar[good];return (int(good.sum()),np.median(abs(rel)),np.mean(abs(rel)<.10),np.mean(rel>.10))
def probe(seq,src):
    v=Video(seq,src);out=[];anchors=v.anchors()[::2]
    for start in anchors:
        anchor=Anchor(v,start);K=anchor.k;grid=grids(v.D[start],K);gray=anchor.im
        for r in trace(v,anchor,'relay'):
            age=r['age'];i=start+age
            if age not in [4,8,12]:continue
            gt=np.linalg.solve(v.gt[i],v.gt[start]);gt[:3,3]/=v.native_scale
            poses=[('gt',gt)]
            if r.get('T') is not None:poses.append(('relay',r['T']))
            for label,T in poses:
                begin=time.perf_counter()
                point=render(grid,K,T,1)[0];z0=point>0
                x0=dict(scene=seq,anchor=start,age=age,frame=i,pose=label,point=float(z0.mean()),pnp=r['pnp'],native_target=int(v.actions[i] in ('write','refresh','fallback')))
                for policy,edge,photo in [('unrestricted',1.e7,False),('edge12',.12,False),('edge12_photo',.12,True)]:
                    if policy!='edge12_photo':surf,u,w=render(grid,K,T,8,edge)
                    mask=photoguard(gray,v.gray(i),surf,u,w) if photo else surf>0
                    # Respect closer point returns also when photo masks the triangle. Original point mask is always present.
                    holes=mask&~z0
                    row=dict(x0,policy=policy,union=float((z0|mask).mean()),extra=float(holes.mean()),surface=float(mask.mean()),restore=int(z0.mean()<.8<=(z0|mask).mean()))
                    # The independent target sensor is in a registered camera. The model-depth target is stored
                    # on 36x64 fixed samples; compare exactly at those samples only, no smoothing targets.
                    sl=np.s_[4::8,4::8];samp=surf[sl];kk=holes[sl]
                    tar=v.D[i] if x0['native_target'] else np.zeros_like(v.D[i])
                    for typ,z,truth,test in [('native',samp,tar,kk),('base_native',point[sl],tar,z0[sl])]:
                        for k,val in zip(('n','absrel','prec10','behind10'),errors(z,truth,test)):row[typ+'_'+k]=val
                    if seq=='7scenes/fire':
                        if i not in gtdep:
                            f=Path(v.src[i]);d=registered_depth(f.with_name(f.name.replace('.color.png','.depth.png')))
                            yy,xx=np.mgrid[:H,:W];xx=np.rint((xx+.5)/.8-.5).astype(int);yy=np.rint((yy+48+.5)/.8-.5).astype(int)
                            gtdep[i]=d[yy,xx]/v.native_scale
                        tar=gtdep[i]
                        for typ,z,test in [('sensor',surf,holes),('base_sensor',point,z0)]:
                            for k,val in zip(('n','absrel','prec10','behind10'),errors(z,tar,test)):row[typ+'_'+k]=val
                    else:
                        for typ in ('sensor','base_sensor'):
                            for k in ('n','absrel','prec10','behind10'):row[typ+'_'+k]=0 if k=='n' else np.nan
                    out.append(row)
    print(seq,len(anchors),len(out),flush=True)
    return out
gtdep={}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=['dev','held']);a=p.parse_args();cv2.setNumThreads(1);rows=[]
    for seq,src in CASES[a.split]:
        rows+=probe(seq,src)
    save(OUT/('surface_'+a.split+'.csv'),rows)
