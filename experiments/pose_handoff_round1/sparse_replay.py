"""CPU preflight using archived per-frame depth grids. Instrumented runtime is CPU correction cost only."""
import numpy as np,cv2,json,sys,time,csv
from pathlib import Path
from replay import ROOT,OUT,teacher_scale,summarize_pose
from sparse_bridge import refine
sys.path.insert(0,str(ROOT/'baseline/lingbot-map-v2'))
from lingbot_map2.utils.load_fn import cover_resize
DATA=ROOT/'evaluation/lingbot2_vs_abot_20261130/data'
def calc(path):
    j=json.loads(path.with_suffix('.json').read_text());m=json.loads((DATA/j['seq']/'manifest.json').read_text())
    with np.load(path) as z:raw=z['poses'];dep=z['depth'];Ks=z['K'];acts=z['actions']
    gt=np.load(m['gt'])[:len(raw)];sc=teacher_scale(raw,gt)
    modes=('stock','half','directional','swapped');out={k:[] for k in modes};rates={k:[] for k in modes};success={k:0 for k in modes}
    old=None;idx=None
    for i,(P,D,K,a) in enumerate(zip(raw,dep,Ks,acts)):
        ref=a in ('write','refresh','fallback','failed_cheap_native','cheap','failed_cheap') or i<8
        if ref:
            image=cv2.imread(m['images'][i],cv2.IMREAD_COLOR);gray=cv2.cvtColor(cover_resize(image,(512,288)),cv2.COLOR_BGR2GRAY)
            c=cv2.goodFeaturesToTrack(gray,maxCorners=600,qualityLevel=.010,minDistance=7,blockSize=5)
            if c is None:xyz=None
            else:
                uv=c[:,0,:];x,y=np.clip((uv/8).astype(int),[0,0],[63,35]).T;d=D[y,x]
                xyz=np.c_[(uv-K[:2,2])/K.diagonal()[:2]*d[:,None],d]
            new=dict(gray=gray,k=K,corners=c,xyz=xyz)
        for k in modes:
            t=time.perf_counter()
            if k=='stock' or old is None or i<8:Q=P
            elif a=='cheap' or not ref:Q=out[k][idx]@np.linalg.solve(raw[idx],P)
            elif a in ('fallback','failed_cheap_native','failed_cheap'):Q=P
            else:
                Q,yes=refine(old,new,out[k][idx],P,k);success[k]+=yes
            rates[k].append(time.perf_counter()-t);out[k].append(Q)
        if ref:old,idx=new,i
    return [dict(seq=j['seq'],n=len(raw),source=path.stem,mode=k,ms_per_image=1000*np.mean(rates[k][32:]),applied=success[k],**summarize_pose(np.array(out[k]),gt,sc,native_poses=raw)) for k in modes]
def main():
    cv2.setNumThreads(1)
    sets=ROOT/'outputs/write_value_round1/motion';rows=[]
    for split in ('discovery','test'):
        for p in sorted(sets.glob(split+'/*/age4.npz')):
            for q in [p,p.with_name('clock.npz')]:
                for r in calc(q):r['split']=split;rows.append(r)
        for d in [x for x in rows if x['split']==split and x['source']=='age4' and x['mode'] in ('stock','directional')]:
            print(d['seq'],d['mode'],round(d['ate_common_m'],4),round(d['rpe_translation_m'],4),round(d['rpe_rotation_deg'],4),round(d['ms_per_image'],3),flush=True)
    with (OUT/'sparse_replay.csv').open('w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
