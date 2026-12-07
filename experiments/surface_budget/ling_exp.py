"""Native dense crop queries against committed LingBot cache. No GT in inference."""
from pathlib import Path
import sys, json, math, time, gc, argparse, os
import numpy as np,torch,cv2
ROOT=Path(__file__).resolve().parents[2]
for p in (ROOT/'baseline/lingbot-map-v2',ROOT/'evaluation/lingbot2_target_speed',ROOT/'experiments/lingbot_motion_pilot'):
 sys.path.insert(0,str(p))
from lingbot_map2 import load_model
from lingbot_map2.aggregator.base import finish_global,unpack_tokens
from lingbot_map2.aggregator.stream import Stream,prepare_global
from lingbot_map2.heads.utils import create_uv_grid,position_grid_to_embed
from robust import RobustStream
from roi import crop_features,choose_roi,supported_pixels
from gauge_path import CommittedAttention,combine_current
from data_geometry import open_sequence
OUT=ROOT/'outputs/surface_budget/ling';TH,TW=128,192
CASES=[('pumpkin_seq-07',16),('fire_seq-03',144),('chess_seq-03',0)]
def dump(p,j):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(j,indent=2,allow_nan=False));t.replace(p)
def save(p,**fields):
 t=p.with_suffix('.tmp.npz');np.savez_compressed(t,**fields);t.replace(p)
def cp(x):return x.detach().float().cpu().numpy().copy()
def sample(x):return cp(x.reshape(288,512)[4::8,4::8])
def key(j):return j<8 or (j-7)%8==0

class Regional(RobustStream):
 def __init__(self,model,mode):
  super().__init__(model,output_device='cuda',refresh_on_failure=True)
  self.mode=mode;self.pos={};self.hist=None;self.last=None;self.anchor_id=-1;self.ord=0;self.credit=0
 def anchor_update(self,img,pred):
  super().anchor_update(img,pred); self.anchor_id=self.rid
  self.anchor.update(rgb=img[0,-1].to(self.model.device).clone(),w2c=np.linalg.inv(self.anchor['c2w']))
 def depth_patch(self,rgb,y,x):
  agg=self.model._native.aggregator;dev=rgb.device;gi=y//16;gj=x//16
  crop=rgb[:,y:y+TH,x:x+TW]
  ids=(torch.arange(TH//16,device=dev)[:,None]*32+torch.arange(TW//16,device=dev)[None]+gi*32+gj).ravel()
  ix=torch.cat([ids.new_tensor([0,1,2,3,4]),5+ids]);N=len(ix)
  s=self._paged
  s.begin()
  try:
   if self.hist is None:self.hist=CommittedAttention(s,N)
   self.hist.plan(s)
  finally:s.rollback()
  with torch.autocast('cuda',dtype=torch.bfloat16):
   feat=crop_features(agg,rgb,y,x)
   tokens=torch.cat([agg.camera_token[0,1],agg.register_token[0,1],feat],dim=0)[None,None]
   sp=agg.position_getter(1,18,32,device=dev)[:,ids]+1
   sp=torch.cat([sp.new_zeros((1,5,2)),sp],dim=1)
   sp[:,0,1]=32 # fixes global normalization scale; special still has no 2D rotation
   rope=agg.rope3d(1,18,32,5,device=dev,f_start=self._count,f_end=self._count+1).index_select(-2,ix)
   vals=[]
   for l,blk in enumerate(agg.global_blocks):
    local=agg.frame_blocks[l](tokens[0],pos=sp)[None]
    if self.model._compiled is None:packed,q,k,v=prepare_global(blk,local,rope)
    else:packed,q,k,v=self.model._compiled[l][0](local,rope)
    hh,lse=self.hist.run(s,l,q)
    v=combine_current(q,k,v,hh,lse,0.)
    att=v[0].transpose(0,1).contiguous()
    full=finish_global(blk,packed,att) if self.model._compiled is None else self.model._compiled[l][1](packed,att)
    tokens=unpack_tokens(full,1,N,5)
    if l in (4,11,17,23):vals.append(torch.cat([local,tokens],dim=-1))
  head=self.model._native.depth_head;old=head._apply_pos_embed
  def pos(z,W,H,ratio=.1):
   n,c,h,w=z.shape;fy,fx=288*h//TH,512*w//TW;sy,sx=y*h//TH,x*w//TW
   k=(c,fy,fx,z.dtype)
   if k not in self.pos:
    f=create_uv_grid(fx,fy,aspect_ratio=512/288,dtype=z.dtype,device=dev)
    a=position_grid_to_embed(f[:1],c)[0,:,:c//2];b=position_grid_to_embed(f[:,:1],c)[:,0,c//2:];self.pos[k]=(a,b)
   a,b=self.pos[k]
   a=a[sx:sx+w].T[None,: ,None,:]*ratio;b=b[sy:sy+h].T[None,:,:,None]*ratio
   return torch.cat([z[:,:c//2]+a,z[:,c//2:]+b],1)
  head._apply_pos_embed=pos
  try: z,c=head([t.float() for t in vals],images=crop[None,None],patch_start_idx=5)
  finally:head._apply_pos_embed=old
  return z.reshape(TH,TW),c.reshape(TH,TW)
 @torch.inference_mode()
 def online(self,frame,persistent):
  before=self.tracking_stats['tracked'];a0=self.anchor_id
  d=super().online(frame,persistent=persistent)
  self.tracked=self.tracking_stats['tracked']!=before;self.ref=a0;self.box=(-1,-1);self.support=None;self.needle=None
  if not self.tracked or self.mode=='matching':return d
  if self.model._compiled is not None:torch.compiler.cudagraph_mark_step_begin()
  depth=d['depth'].reshape(288,512);conf=d['depth_conf'].reshape(288,512)
  rgb=frame.reshape(3,288,512);pose=d['poses_c2w'].reshape(4,4)
  self.ord+=1
  if self.mode.startswith('quarter_') and self.ord%4!=0:return d
  if self.mode=='burst_guided':
   self.credit=min(8,self.credit+1)
   if self.credit<4 or float((conf<=0).float().mean())<=.02:return d
   self.credit-=4
  trusted=supported_pixels(self.anchor,rgb,depth,conf,pose,self.rays);self.support=trusted
  if self.mode.startswith('gate_') and float((conf<=0).float().mean())<=.02:return d
  if self.mode in ('guided','gate_guided','quarter_guided','burst_guided'):y,x,_=choose_roi(~trusted)
  elif self.mode in ('border','gate_border','quarter_border'):
   k=(self.ord//4-1) if self.mode=='quarter_border' else self.ord-1
   y,x=((0,0),(0,320),(160,320),(160,0))[k%4]
  else:y,x=80,160
  self.box=(y,x);rr=(slice(y,y+TH),slice(x,x+TW))
  z,c=self.depth_patch(rgb,y,x)
  used=trusted[rr] & torch.isfinite(z) & (z>0) & (depth[rr]>0)
  quot=(depth[rr][::4,::4]/z[::4,::4].clamp_min(1e-7))[used[::4,::4]]
  scale=quot.median().clamp(.4,2.5) if quot.numel()>=16 else 1.
  fill=~trusted[rr] & torch.isfinite(z) & (z>0)
  self.needle=fill
  new=depth.clone();new[rr]=torch.where(fill,z*scale,depth[rr])
  fresh=conf.clone();fresh[rr]=torch.where(fill,c,conf[rr])
  d['depth']=new.reshape_as(d['depth']);d['depth_conf']=fresh.reshape_as(d['depth_conf'])
  return d

class RegionalMemory(Regional):
 """Output-side point overlay, independent of the router and native model state."""
 def __init__(self,model,router='quarter_guided'):
  super().__init__(model,router)
  self.world=None
  self.transport=None

 def new_points(self,depth,K,pose):
  y,x=self.box
  row,col=torch.where(self.needle)
  z=depth[row+y,col+x]
  xc=(col+x-K[0,2])*z/K[0,0]
  yc=(row+y-K[1,2])*z/K[1,1]
  camera=torch.stack((xc,yc,z))
  return pose[:3,:3]@camera+pose[:3,3:4]

 def reproject(self,depth,confidence,K,pose):
  # Rigid C2W rotation / translation from the unmodified tracker.
  camera=pose[:3,:3].T@(self.world-pose[:3,3:4])
  z=camera[2]
  x=(K[0,0]*camera[0]/z+K[0,2]).round().long()
  y=(K[1,1]*camera[1]/z+K[1,2]).round().long()
  h,w=depth.shape
  valid=(x>=0)&(x<w)&(y>=0)&(y<h)&torch.isfinite(z)&(z>0)
  idx=torch.where(valid,y*w+x,h*w)
  visible=torch.full((h*w+1,),float('inf'),device=depth.device,dtype=depth.dtype)
  visible.scatter_reduce_(0,idx,z,reduce='amin',include_self=True)
  visible=visible[:-1].reshape(h,w)
  # Current neural repairs have positive confidence and take precedence.
  self.transport=(confidence==0)&torch.isfinite(visible)
  return torch.where(self.transport,visible,depth),torch.where(self.transport,1.,confidence)

 @torch.inference_mode()
 def online(self,frame,persistent):
  pred=super().online(frame,persistent)
  self.transport=None
  if not self.tracked:
   self.world=None
   return pred
  depth=pred['depth'].reshape(288,512);confidence=pred['depth_conf'].reshape(288,512)
  K=pred['intrinsics'].reshape(3,3);pose=pred['poses_c2w'].reshape(4,4)
  # The cached source consists exclusively of current-frame native crop predictions.
  new=self.new_points(depth,K,pose) if self.needle is not None else None
  if self.world is not None:
   z,c=self.reproject(depth,confidence,K,pose)
   pred['depth']=z.reshape_as(pred['depth'])
   pred['depth_conf']=c.reshape_as(pred['depth_conf'])
  if new is not None:self.world=new
  return pred
def run(model,seq,st,name,mode,frames,rep,save_arrays):
 dr=OUT/f'{name}_{st}';dr.mkdir(exist_ok=True,parents=True)
 jp=dr/f'{mode}.r{rep}.json'
 if jp.exists():return
 torch.cuda.synchronize();gc.collect();cv2.setRNGSeed(42);torch.manual_seed(42)
 if mode=='full':ss=Stream(model,output_device='cuda')
 elif mode in ('quarter_memory','quarter_border_memory'):
  ss=RegionalMemory(model,'quarter_guided' if mode=='quarter_memory' else 'quarter_border')
 else:ss=Regional(model,'matching' if mode=='key4' else mode)
 model._stream=ss;rows=[];warm=None;torch.cuda.reset_peak_memory_stats();lastkey=-1
 try:
  for j,x in enumerate(frames):
   i=st+j;ss.rid=i
   native_key=(j<8 or (j-7)%4==0) if mode=='key4' else key(j)
   torch.cuda.synchronize();bt=time.perf_counter();d=ss.online(x,persistent=native_key);torch.cuda.synchronize();sec=time.perf_counter()-bt
   if d is None:continue
   if j==15:warm=sample(d['depth'][-1]);warm_pose=cp(d['poses_c2w'][-1])
   if j<16:
    if native_key:lastkey=i
    continue
   box=getattr(ss,'box',(-1,-1));bm=np.zeros((288,512),bool);repl=bm.copy();p=getattr(ss,'needle',None)
   if box[0]>=0:
    y,xx=box;bm[y:y+TH,xx:xx+TW]=True;repl[y:y+TH,xx:xx+TW]=p.cpu().numpy()
   rows.append(dict(ids=i,sec=sec,pose=cp(d['poses_c2w'][-1]),K=cp(d['intrinsics'][-1]),z=sample(d['depth'][-1]),conf=sample(d['depth_conf'][-1]),key=key(j),tracked=getattr(ss,'tracked',False),anchor_ids=getattr(ss,'ref',lastkey),roi=bm[4::8,4::8],repair=repl[4::8,4::8]))
   if mode=='key4':rows[-1]['native_key']=native_key
   if mode in ('quarter_memory','quarter_border_memory'):
    mm=ss.transport
    rows[-1]['memory']=np.zeros((36,64),bool) if mm is None else mm[4::8,4::8].cpu().numpy().copy()
   if native_key:lastkey=i
 finally:ss.close()
 pack={k:np.asarray([r[k] for r in rows]) for k in rows[0]}
 assert np.isfinite(pack['z']).all() and (pack['z']>0).all()
 if save_arrays:save(dr/f'{mode}.npz',**pack,warm_id=st+15,warm_z=warm,warm_pose=warm_pose)
 dt=pack['sec'];s=dict(clip=name,start=st,mode=mode,rep=rep,n=len(rows),tracked=int(pack['tracked'].sum()),roi_calls=int(pack['roi'].reshape(len(dt),-1).any(1).sum()),fps=float(1/dt.mean()),p95_ms=float(np.quantile(dt,.95)*1000),GiB=torch.cuda.max_memory_allocated()/2**30)
 if mode=='key4':s.update(native_keys=int(pack['native_key'].sum()),fallbacks=int((~pack['native_key'] & ~pack['tracked']).sum()))
 dump(jp,s);print(s,flush=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--eager',action='store_true');ap.add_argument('--extra',action='store_true');ap.add_argument('--quarter',action='store_true');ap.add_argument('--memory',action='store_true');ap.add_argument('--last',action='store_true');ap.add_argument('--reps',type=int,default=1);a=ap.parse_args()
 cv2.setNumThreads(2);torch.set_num_threads(2);w=ROOT/'weight/lingbot-map-v2-base-streaming';model=load_model(w/'model_weights.pt',config=w/'config.json',device='cuda',compile=not a.eager,depth=True)
 groups=[(rep,scene,st) for rep in range(a.reps) for scene,st in CASES] if a.quarter or a.memory or a.last else [(None,scene,st) for scene,st in CASES]
 for only_rep,scene,st in groups:
  seq=open_sequence('7scenes/'+scene);frames=[model.prepare(str(p)).to(model.device) for p in seq.images[st:st+96]]
  if a.extra or a.quarter or a.memory or a.last:
   # Exercise the crop and a subsequent native commit before profiling.
   temp=Regional(model,'guided'); model._stream=temp
   for j,x in enumerate(frames[:24]):temp.rid=st+j;temp.online(x,persistent=key(j))
   temp.close();torch.cuda.synchronize()
  order=['full','matching','fixed','guided','border','gate_border','gate_guided'] if a.extra else ['full','matching','fixed','guided']
  if a.quarter:order=['quarter_border','quarter_guided','burst_guided']
  if a.memory:order=['quarter_memory']
  if a.last:order=['key4','quarter_border_memory']
  for rep in (range(a.reps) if only_rep is None else [only_rep]):
   for mode in (order if rep==0 else order[::-1]):run(model,seq,st,scene,mode,frames,rep+(2 if (a.extra or a.quarter or a.memory or a.last) else 0),rep==0)
if __name__=='__main__':main()
