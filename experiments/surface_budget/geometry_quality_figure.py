"""Select the peak-novelty Pumpkin frame by independent GT; show all policies on the same rays."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from geometry_select import OUT,open_sequence
from geometry_points import raster
s,st='pumpkin_seq-07',16;clip=f'{s}_{st}';seq=open_sequence('7scenes/'+s);gt=np.load(OUT/(clip+'.npz'))
nf=(gt['mask']==2).sum((1,2))/np.maximum(1,(gt['depth']>0).sum((1,2)));j=np.argmax(nf*(~gt['key']));rid=int(gt['ids'][j]);sel=gt['mask'][j]==2
with Image.open(seq.images[rid]) as im:rgb=im.convert('RGB').resize((512,384),Image.Resampling.BICUBIC).crop((0,48,512,336))
W,H=304,171; title=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',17);f=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
canvas=Image.new('RGB',(W*4,510),'white');d=ImageDraw.Draw(canvas);d.text((5,3),f'Pumpkin, frame {rid}: only surfaces absent from every previous committed GT view are colored',font=title,fill='black')
d.text((5,30),'Green: within 5 cm depth   |   Orange: supported but farther than 5 cm   |   Magenta: missing   |   White: neural crop',font=f,fill='black')
for jrow,fam in enumerate(['ling','abot']):
 root=OUT.parent/fam/clip
 if not (root/'guided.npz').exists():continue
 full=np.load(root/'full.npz');warm=int(full['warm_id'].ravel()[-1]);target=seq.frame(warm).depth[4::8,4::8];wz=raster(full['warm_z']);v=(wz>0)&(target>0);scale=np.median(target[v]/wz[v])
 for col,m in enumerate(['matching','fixed','guided','full']):
  a=np.load(root/(m+'.npz'));k=int(np.where(a['ids']==rid)[0][0]);z=a['z'][k]*scale;valid=np.isfinite(z)&(z>0)&(a['conf'][k]>0);hit=valid&(np.abs(z-gt['depth'][j])<=.05)
  colors=[(49,211,77),(248,160,3),(219,30,160)];imgs=np.array(rgb.resize((W,H),Image.Resampling.LANCZOS)).astype(float)
  for c,mask in zip(colors,[sel&hit,sel&valid&~hit,sel&~valid]):
   b=np.array(Image.fromarray(mask).resize((W,H),Image.Resampling.NEAREST));imgs[b]=.22*imgs[b]+.78*np.array(c)
  tile=Image.fromarray(imgs.astype('uint8'));pen=ImageDraw.Draw(tile)
  if 'roi' in a and a['roi'][k].any():
   yy,xx=np.where(a['roi'][k]);pen.rectangle((xx.min()*W/64,yy.min()*H/36,(xx.max()+1)*W/64-1,(yy.max()+1)*H/36-1),outline='white',width=2)
  x=col*W;y=58+jrow*218
  d.text((x+5,y),f'{"LingBot" if fam=="ling" else "ABot"} / {m}',fill='black',font=f)
  canvas.paste(tile,(x,y+22));d.text((x+5,y+195),f'Within 5 cm: {100*np.mean(hit[sel]):.1f}% of {int(sel.sum())} new rays',font=f,fill='black')
canvas.save(OUT/'pumpkin_quality_comparison.jpg',quality=94)
