"""Native vs hybrid full-write frames and depth gauge sensitivity checks. Geometry GT only at scoring."""
from score_common import *
def main():
 data=[]
 for model in ('ling','abot'):
  for c in json.loads((OUT/'geometry/selection.json').read_text())['chosen']:
   s=c['scene'];st=c['start'];fp=OUT/model/f'{s}_{st}'
   if not all((fp/(m+'.npz')).exists() for m in ['full','matching','fixed','guided']):continue
   D={m:read(fp/(m+'.npz')) for m in ['full','matching','fixed','guided']}
   G=load_gt(s,st);seq=open_sequence('7scenes/'+s)
   keys=np.array(D['full']['key'],bool);poses=G['c2w'][keys];arr={}
   for m,a in D.items():
    wid=int(a['warm_id']);wg=seq.frame(wid).depth[4::8,4::8];w=raster(a['warm_z']);v=(wg>0)&(w>0)
    sc=float(np.median(wg[v]/w[v]));ya=raster(a['z'])*sc;mask=(G['mask']==2)&(~keys[:,None,None]);success=(raster(a['conf'])>0)&(abs(ya-G['depth'])<=.05)&mask
    ate,rpe=pose_err(a['pose'][keys],poses)
    arr[m]=dict(scale=sc,individually_calibrated_new5_pct=float(100*success.sum()/mask.sum()),key_ate_cm=100*ate,key_to_key_rpe_deg=rpe)
   # Angle/length of the per-step pose difference for identical crop budget strategies.
   r=lambda a:R.from_matrix(a['pose'][:,:3,:3]);delta=(r(D['fixed']).inv()*r(D['guided'])).magnitude()
   arr['check']=dict(fixed_guided_rot_max_deg=float(np.rad2deg(delta.max())),fixed_guided_translation_max_model_units=float(np.linalg.norm(D['fixed']['pose'][:,:3,3]-D['guided']['pose'][:,:3,3],axis=1).max()),fixed_guided_same_fallbacks=bool(np.array_equal(D['fixed']['tracked'],D['guided']['tracked'])))
   data.append(dict(model=model,scene=s,start=st,metrics=arr))
 (OUT/'state_and_scale.json').write_text(json.dumps(data,indent=2,allow_nan=False))
 for d in data:
  x=d['metrics'];print(d['model'],d['scene'],'key-ATE cm native/match',*[round(x[m]['key_ate_cm'],2) for m in ['full','matching']],'scale ratio',round(x['matching']['scale']/x['full']['scale'],3),'fixed_guided_rot_max_deg',round(x['check']['fixed_guided_rot_max_deg'],4))
if __name__=='__main__':main()
