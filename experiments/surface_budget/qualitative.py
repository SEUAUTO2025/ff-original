"""Show the single highest GT-new fraction ordinary frame in each predetermined clip; not selected by candidate result."""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw,ImageFont
from score_common import BASE,OUT,load_gt,open_sequence,raster
def main():
 cfg=json.loads((OUT/'geometry/selection.json').read_text());fontroot='/usr/share/fonts/truetype/dejavu/'
 def font(size,b=False):
  try:return ImageFont.truetype(fontroot+('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf'),size)
  except OSError:return ImageFont.load_default()
 for model in ['ling','abot']:
  w,h=448,252;label=34;margin=12;move=w+margin;rgbbox=(w*4+5*margin,105+3*(h+label+margin))
  canvas=Image.new('RGB',rgbbox,'white');draw=ImageDraw.Draw(canvas)
  draw.text((margin,9),f'{model.upper()} | Mapping newly visible surfaces',font=font(25,True),fill='#182235')
  draw.text((margin,46),'Same frame and crop budget. On GT-new rays: green = supported & correct within 5 cm; magenta = wrong or absent. Yellow = compute window.',font=font(16),fill='#334155')
  done=0
  for i,c in enumerate(cfg['chosen']):
   scene,st=c['scene'],c['start'];fp=OUT/model/f'{scene}_{st}';modes=['matching','fixed','guided'];files=[fp/(m+'.npz') for m in [*modes,'full']]
   if not all(p.exists() for p in files):continue
   gt=load_gt(scene,st);gmask=gt['mask'];eligible=~gt['key'].astype(bool);novel=(gmask==2).sum((1,2))/np.maximum((gt['depth']>0).sum((1,2)),1)
   idx=np.where(eligible)[0][np.argmax(novel[eligible])];rid=gt['ids'][idx];seq=open_sequence('7scenes/'+scene)
   with Image.open(seq.images[rid]) as im:rgb=np.array(im.convert('RGB').resize((512,384),Image.Resampling.BILINEAR).crop((0,48,512,336)))
   with np.load(fp/'full.npz') as f:
    warm=raster(f['warm_z']);g=seq.frame(int(f['warm_id'])).depth[4::8,4::8];v=(g>0)&(warm>0);scale=np.median(g[v]/warm[v])
   base_y=83+i*(h+label+margin); title=f'{scene.split("_")[0]}, frame {rid}'
   for j,m in enumerate([None,*modes]):
    xx=margin+j*move;yy=base_y+label
    draw.text((xx,base_y+3),title if not m else {'fixed':'Fixed crop','matching':'Matching','guided':'Guided crop'}[m],font=font(17,True),fill='#182235')
    cell=Image.fromarray(rgb).resize((w,h));overlay=ImageDraw.Draw(cell,'RGBA')
    if m:
     with np.load(fp/(m+'.npz')) as a:
      k=np.searchsorted(a['ids'],rid);assert a['ids'][k]==rid
      z=raster(a['z'])[k];hit=(raster(a['conf'])[k]>0)&(abs(scale*z-gt['depth'][idx])<=.05)
      if 'roi' in a and a['roi'][k].any():
       rr,cc=np.where(a['roi'][k]);overlay.rectangle([cc.min()*w/64,rr.min()*h/36,(cc.max()+1)*w/64,(rr.max()+1)*h/36],outline=(255,213,40,255),width=2)
      for gy,gx in zip(*np.where(gmask[idx]==2)):
       px=(gx+.5)*w/64;py=(gy+.5)*h/36;col=(23,217,130,225) if hit[gy,gx] else (239,51,137,225)
       overlay.ellipse((px-2,py-2,px+2,py+2),fill=col)
    canvas.paste(cell,(xx,yy))
   done+=1
  if done==3:canvas.save(OUT/model/'examples.jpg',quality=91)
if __name__=='__main__':main()
