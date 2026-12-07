"""Scientific overlay of stage geometry: select peaks by precomputed GT newly visible fraction only."""
from PIL import Image,ImageDraw,ImageFont
import numpy as np,json
from geometry_select import OUT,open_sequence
W,H=384,216
rows=[];captures=[]
for scene in ['pumpkin_seq-07_16','fire_seq-03_144','chess_seq-03_0']:
 gt=np.load(OUT/(scene+'.npz'));name,st=scene.rsplit('_',1);seq=open_sequence('7scenes/'+name)
 pct=((gt['mask']==2).sum((1,2))/np.maximum(1,(gt['depth']>0).sum((1,2))));pct[gt['key']]=-1
 i=int(np.argmax(pct));rid=int(gt['ids'][i]);last=rid-(rid-int(st)-7)%8
 def rgb(r):
  with Image.open(seq.images[r]) as im:return im.convert('RGB').resize((512,384),Image.Resampling.BICUBIC).crop((0,48,512,336)).resize((W,H),Image.Resampling.BILINEAR)
 old=rgb(last);cur=rgb(rid);lab=Image.fromarray(gt['mask'][i]).resize((W,H),Image.Resampling.NEAREST)
 c=np.array(cur,dtype=float);l=np.array(lab);c[l==2]=.45*c[l==2]+.55*np.array([255,42,16]);rgb3=Image.fromarray(np.rint(c).astype('uint8'))
 rows.append([old,cur,rgb3]);captures.append((name,rid,last,pct[i]*100))
fig=Image.new('RGB',(3*W,3*(H+30)+52),'white');draw=ImageDraw.Draw(fig);f=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
for k,title in enumerate(['Last committed RGB','Current RGB','Red = confirmed new vs all past commits']):draw.text((k*W+8,6),title,font=f,fill='black')
for j,row in enumerate(rows):
 y=33+j*(H+30);s,r,prev,pct=captures[j];draw.text((6,y),f'{s}     ref {prev} -> current {r}     {pct:.1f}% of valid RGB-D rays newly visible (peak frame)',fill='black',font=f)
 for k,im in enumerate(row):fig.paste(im,(k*W,y+23))
fig.save(OUT/'new_surface_examples.jpg',quality=91);print(captures)
