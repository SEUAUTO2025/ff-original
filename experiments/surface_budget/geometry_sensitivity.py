"""Fixed outputs, tighten and loosen RGB-D geometric tolerance; no retuning/routing."""
from geometry_labels import *
from geometry_points import point_counts,raster
def main():
 out=[];settings={'tight':(.02,.01),'usual':(.03,.015),'loose':(.05,.025)}
 for clip in json.loads((OUT/'selection.json').read_text())['chosen']:
  name,st=clip['scene'],clip['start'];id=f'{name}_{st}';gt=np.load(OUT/(id+'.npz'));seq=open_sequence('7scenes/'+name)
  methods={};counts={}
  for fam in ('ling','abot'):
   b=OUT.parent/fam/id
   f=np.load(b/'full.npz');wid=int(f['warm_id'].ravel()[-1]);z=raster(f['warm_z']);d=seq.frame(wid).depth[4::8,4::8];v=np.isfinite(z)&(z>0)&(d>0);scale=np.median(d[v]/z[v])
   for k in ('fixed','guided'):
    a=np.load(b/(k+'.npz')); zz=raster(a['z'])*scale;valid=(raster(a['conf'])>0)&np.isfinite(zz)&(zz>0)
    methods[(fam,k)]=zz,valid
  refs=[];totals={lab:0 for lab in settings}
  for j in range(T):
   ix=j-WARM;i=st+j
   if key(j):
    ref=seq.frame(i);refs.append((np.linalg.inv(ref.c2w),ref.K,ref.depth));continue
   if j<WARM:continue
   g=gt['c2w'][ix];d=gt['depth'][ix];uv=np.stack([X,Y,np.ones_like(X)],axis=-1);r=uv@np.linalg.inv(gt['K'][ix]).T;xyz=r*d[...,None]
   for lab,(ab,rel) in settings.items():
    new=d>0
    for ir,k,z in refs:
     _,off,oc=visibility(xyz,d>0,k,ir@g,z,ab,rel);new &= off|oc
    if lab=='usual':np.testing.assert_array_equal(new,gt['mask'][ix]==2)
    totals[lab]+=int(new.sum())
    for m,(pred,valid) in methods.items():
     n=counts.setdefault((lab,*m),np.zeros(4,dtype=int));n+=point_counts(pred[ix],d,valid[ix],new,r)
  summary={}
  for lab in settings:
   x={}
   for fam,m in methods:
    h,p,b,t=counts[(lab,fam,m)];pr=h/max(p,1);rec=b/max(t,1);x[fam+'_'+m]=round(100*2*pr*rec/max(pr+rec,1e-9),2)
   summary[lab]=dict(points=totals[lab],**x)
  out.append(dict(clip=id,metrics_new_f1=summary));print(id,summary,flush=True);(OUT/'tolerance_sensitivity.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
