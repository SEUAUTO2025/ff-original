from pathlib import Path
import csv,json
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/write_value_round1/depth_refresh';P=ROOT/'outputs/write_value_round1/prefix'
rows=[r for r in csv.DictReader((P/'metrics.csv').open()) if r['split']=='test'];d=[r for r in rows if r['policy']=='directwarp'];assert len(d)==3
mean=sum(float(r['speedup']) for r in d)/3
fkey=lambda k:float(next(r['f1_5cm'] for r in rows if r['policy']==k and r['seq']=='7scenes/office'))
loss=fkey('age4')-fkey('directwarp');ok=mean>1 and loss<=1
(OUT/'trigger.json').write_text(json.dumps(dict(run=ok,mean_speedup=mean,office_f1_drop_pp=loss,required_mean_speedup='>1',max_f1_drop_pp=1),indent=2))
if not ok:(OUT/'not_triggered').touch();(OUT/'GPU_done').touch()
print('RUN' if ok else 'STOP')
