import numpy as np,json,time
from pathlib import Path
import PIL
from PIL import Image
from fastthumb import thumbnail
root=Path(__file__).resolve().parents[2]
cases=['kitti/10','vbr/campus_train1_processed_aligned','7scenes/pumpkin']
result={}
for seq in cases:
 m=json.loads((root/'evaluation/lingbot2_vs_abot_20261130/data'/seq/'manifest.json').read_text())
 # Contiguous held-out segment used for live timing, and independent equally-spaced positions including endpoints.
 ids=sorted(set(range(159,255))|set(np.linspace(0,len(m['images'])-1,25,dtype=int).tolist()))
 n_bad=0;nd_bad=0;md=0.;files=[];modes=set();sizes=set()
 for i in ids:
  with Image.open(m['images'][i]) as im:
   im.load();modes.add(im.mode);sizes.add(im.size)
   target=np.asarray(im.convert('L').resize((32,18),Image.Resampling.BILINEAR),float)/255
   got=thumbnail(im);md=max(md,np.abs(got-target).max());n_bad+=int(np.count_nonzero(got!=target))
   arr=np.asarray(im);nd_bad+=int(np.count_nonzero(thumbnail(arr)!=target))
   if len(files)<24:files.append(im.copy())
 def run(method):
  t=time.perf_counter()
  for im in files:
   if method=='pil':
    np.asarray(im.convert('L').resize((32,18),Image.Resampling.BILINEAR),float)/255
   else:thumbnail(im)
  return (time.perf_counter()-t)*1000/len(files)
 times={k:[] for k in ['fast','pil']}
 for k in range(6):
  for p in (['pil','fast'] if k%2==0 else ['fast','pil']): times[p].append(run(p))
 result[seq]=dict(frames=len(ids),pixels=len(ids)*32*18,pil_mismatch_pixels=n_bad,np_mismatch_pixels=nd_bad,max_abs_error=md,mode=sorted(modes),size=list(sizes),timings_ms={k:float(np.median(v[1:])) for k,v in times.items()},repeats=times)
 assert not n_bad and not nd_bad,(seq,result[seq])
 print(seq,result[seq],flush=True)
result['pillow']=PIL.__version__
(root/'outputs/key4_effect_v2/fastthumb_validation.json').write_text(json.dumps(result,indent=2))
