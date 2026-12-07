"""Compare both paths only on non-key frames under *both* key schedules."""
from score_common import *

def main():
    rows=[]
    for model in ['ling','abot']:
        for c in json.loads((OUT/'geometry/selection.json').read_text())['chosen']:
            scene,st=c['scene'],c['start']; folder=OUT/model/f'{scene}_{st}'
            gt=load_gt(scene,st); seq=open_sequence('7scenes/'+scene)
            native=read(folder/'full.npz'); k4=read(folder/'key4.npz'); qmem=read(folder/'quarter_memory.npz')
            warmgt=seq.frame(int(native['warm_id'])).depth[4::8,4::8]
            def scale(d):
                z=raster(d['warm_z']); v=(warmgt>0)&(z>0)&np.isfinite(z)
                return np.median(warmgt[v]/z[v])
            keep=~k4['native_key'].astype(bool)&~gt['key'].astype(bool)
            rowsel=(gt['mask']==2)&keep[:,None,None]
            def hit(d,s):
                z=raster(d['z'])*s
                return float(100*((raster(d['conf'])>0)&(abs(z-gt['depth'])<=.05)&rowsel).sum()/rowsel.sum())
            s=scale(native)
            rows.append(dict(model=model,scene=scene,frames=int(keep.sum()),new_rays=int(rowsel.sum()),key4_hit=hit(k4,s),quarter_memory_hit=hit(qmem,s),key4_own_scale_hit=hit(k4,scale(k4)),quarter_memory_own_scale_hit=hit(qmem,scale(qmem))))
    (OUT/'shared_ordinary.json').write_text(json.dumps(rows,indent=2));print([(r['model'],r['scene'],round(r['key4_hit'],1),round(r['quarter_memory_hit'],1)) for r in rows])
if __name__=='__main__':main()
