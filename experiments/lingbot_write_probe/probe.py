import json,math
from pathlib import Path
import torch,numpy as np
from lingbot_map2 import load_model
from lingbot_map2.aggregator.stream import Stream
from lingbot_map2.utils.load_fn import uniform_keyframe_ids
out=Path('outputs/lingbot_write_probe')
w=Path('weight/lingbot-map-v2-base-streaming')
def take(p):
 return [p[k][-1].float().cpu().numpy().reshape(sh).copy() for k,sh in [('poses_c2w',(4,4)),('intrinsics',(3,3)),('depth',(288,512))]]
def correspond(old,cur):
 a,k,z=old;b,l,d=cur
 y,x=np.mgrid[8:288:16,8:512:16]; xy=np.stack([x,y,np.ones_like(x)],-1).reshape(-1,3)
 pts=(xy@np.linalg.inv(l).T)*d[y,x].reshape(-1,1)
 T=np.linalg.inv(a)@b;pts=pts@T[:3,:3].T+T[:3,3];uv=pts@k.T;uv=uv[:,:2]/uv[:,2:].clip(1e-6)
 u,v=np.rint(uv).astype(int).T
 ok=(u>=0)&(u<512)&(v>=0)&(v<288)&(pts[:,2]>0)
 u=u.clip(0,511);v=v.clip(0,287); ok &= abs(z[v,u]-pts[:,2])<0.08*pts[:,2]
 return v//16*32+u//16,ok
def modify(s,old,cur,mode,seed):
 c=s._paged; t=c.count-1; pages=dict(c.active); src,ok=correspond(old,cur); n=len(src)
 if mode=='copy': src=np.arange(n);ok[:]=True
 if mode=='random':
  # Same correspondence field, same number of native patches, random repair locations.
  ok=np.random.default_rng(seed).permutation(ok)
 src=torch.as_tensor(src,device='cuda'); mask=torch.as_tensor(ok,device='cuda')
 def phase(i):return s.model._native.aggregator.rope3d(1,18,32,5,device=src.device,f_start=i,f_end=i+1).reshape(581,-1)[5:]
 ratio=(phase(t)*phase(t-1)[src].conj())[:,None,:]
 for pool in c.pool:
  prior=pool[pages[t-1]][:,src].clone()
  rot=torch.view_as_complex(prior[0].float().reshape(n,16,-1,2))*ratio
  prior[0]=torch.view_as_real(rot).flatten(-2)
  pool[pages[t]][:,mask]=prior[:,mask]
 return float(ok.mean())
@torch.inference_mode()
def main():
 m=load_model(w/'model_weights.pt',config=w/'config.json',compile=False,depth=True,max_frames=128)
 for start in (0,160,320):
  for ds in ('kitti/09','7scenes/chess'):
   meta=json.loads((Path('evaluation/lingbot2_vs_abot_20261130/data')/ds/'manifest.json').read_text())
   step=math.ceil(meta['frames']/320); cut=8+4*step; end=cut+33
   commits=set(uniform_keyframe_ids(meta['frames'])) # keep original periodic alignment after local bootstrap
   assert start+cut in commits
   base={}
   for mode in ['native','repeat','skip','copy','warp','random']:
    s=Stream(m,output_device='cuda');m._stream=s;rows=[];reuse=None
    for i,path in enumerate(meta['images'][start:start+end]):
     persist=i<8 or start+i in commits
     p=s.online(m.prepare(path),persistent=persist and not(i==cut and mode=='skip'))
     if p is None:continue
     cur=take(p)
     if i==cut and mode in ('copy','warp','random'):reuse=modify(s,old,cur,mode,start+42)
     if persist:old=cur
     if i<cut:continue
     if mode=='native':base[i]=cur
     ref=base[i]; R=cur[0][:3,:3].T@ref[0][:3,:3]; angle=np.degrees(np.arctan2(np.linalg.norm([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]])/2,(np.trace(R)-1)/2))
     rows.append([i-cut,float(angle),float(np.linalg.norm(cur[0][:3,3]-ref[0][:3,3])),float(np.mean(abs(cur[2]-ref[2])/np.maximum(ref[2],1e-5)))])
    s.close()
    assert np.isfinite(rows).all() and max(rows[0][1:])<1e-4
    name=ds.replace('/','_')+'_'+str(start)+'_'+mode
    (out/(name+'.json')).write_text(json.dumps(dict(reuse=reuse,rows=rows)))
    print(name,reuse,np.mean(np.array(rows)[1:],0).round(6),flush=True)
main()
