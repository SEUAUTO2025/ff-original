"""Retrospective, stratified age/outcome diagnostic from the already finished first rollout."""
from pathlib import Path
import json,csv
import numpy as np
from scipy.stats import rankdata
from quality import ROOT, OUT, DATA, rgb, design, GROUPS
from lingbot_map2.utils.load_fn import load_images, uniform_keyframe_ids

def report():
    records=[]
    brightness={}
    flows={}
    for file in sorted((OUT/'rollout').glob('*.json')):
        row=json.loads(file.read_text());seq=row['seq'];pol=row['policy']
        if pol in ['none','native']:continue
        z=np.load(file.with_suffix('.npz'));ids=z['raw_frame'].tolist();df=z['difference']
        m=json.loads((DATA/seq/'manifest.json').read_text())
        writes=uniform_keyframe_ids(m['frames'],prefix=8)
        age=np.zeros(576,int)
        screen=np.zeros(576,int)
        def get_rgb(i):
            if (seq,i) not in brightness:
                brightness[(seq,i)]=rgb(load_images([m['images'][i]]))
            return brightness[(seq,i)]
        for at,tiles in zip(row['writes'],row['selected']):
            prev=writes[writes.index(at)-1]
            if (seq,at) not in flows:flows[(seq,at)]=design(get_rgb(prev),get_rgb(at))[0]
            age=age[flows[(seq,at)]]+1;age[np.isin(GROUPS,tiles)]=0
            screen=screen+1;screen[np.isin(GROUPS,tiles)]=0
            t=sum(i<at for i in ids)
            vals=df[t+1] # current write's next-frame read, with all earlier perturbations retained
            records.append(dict(seq=seq,frame=at,pol=pol,age=age.mean(),screen=screen.mean(),max=age.max(),foreground_age=age[np.isin(GROUPS,[5,6])].mean(),depth=float(vals[0]),rot=float(vals[1]),tr=float(vals[2]),loss=float(vals@np.array([1,4,1]))))
    out=OUT/'age_audit.csv'
    with out.open('w') as fp:
        w=csv.DictWriter(fp,records[0]);w.writeheader();w.writerows(records)
    R=[]
    for x in ['age','screen','foreground_age','max']:
        for y in ['loss','depth','rot','tr']:
            for ds in sorted(set(r['seq'] for r in records))+['all']:
                pear=[]
                for seq,frame in sorted(set((r['seq'],r['frame']) for r in records)):
                    if ds!='all' and ds!=seq:continue
                    rr=[r for r in records if r['seq']==seq and r['frame']==frame]
                    a=rankdata([r[x] for r in rr]);b=rankdata([r[y] for r in rr])
                    if a.std() and b.std():pear.append(float(np.corrcoef(a,b)[0,1]))
                if pear:R.append(dict(input=x,output=y,seq=ds,events=len(pear),mean_within_event_spearman=float(np.mean(pear))))
    dest=OUT/'age_audit_summary.csv'
    with dest.open('w') as fp:
        w=csv.DictWriter(fp,R[0]);w.writeheader();w.writerows(R)
    print([r for r in R if r['seq']=='all' and r['output'] in ('loss','depth')])
if __name__=='__main__':report()
