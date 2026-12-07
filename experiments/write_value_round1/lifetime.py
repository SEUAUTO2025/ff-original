"""Prospective allocation by world-material write age under unchanged neural history clock."""
from pathlib import Path
import csv, json, sys
import numpy as np
import torch
import cv2
from quality import ROOT,OUT,Frames,Write,chosen,design,response,rgb,GROUPS,differences,sequence_loss,put
sys.path.insert(0,str(ROOT/'experiments/key4_refresh_value'))
from metrics import summarize_pose,teacher_scale
DEST=OUT.parent/'lifetime'
SCENES=['kitti/00','7scenes/redkitchen','vbr/campus_train0_processed_aligned']
MODES=['native','position','random0','random1','round_robin','screen_age','material_age','material_age_pos','burst','future']
TILES=[[5,6],[0,3],[1,4],[2,7]]
def selection(k,t,r,old,src,model,X):
    transported=old[src]+1
    value=old+1 if k=='screen_age' else transported
    priority=(np.asarray(model['pos'])-np.min(model['pos']))/np.ptp(model['pos'])
    # Exclude any content prior in equal-age ties except the predeclared fixed tie ordering.
    tie=np.asarray([5,2,4,3,0,7,6,1],dtype=float)*1e-6
    if k in ['position','random0','random1','future']:
        groups=chosen(X,k,model,seed=r)
    elif k=='round_robin':groups=TILES[t%4]
    elif k=='burst':groups=list(range(8)) if (t+1)%4==0 else []
    elif k in ['screen_age','material_age','material_age_pos']:
        score=np.bincount(GROUPS,weights=value,minlength=8)/72
        if k=='material_age_pos':score+=.75*priority
        groups=np.argsort(-(score+tie),kind='stable')[:2]
    else:raise ValueError(k)
    # For screen_age the policy tracks screen age; actual material age is tracked separately by the evaluator.
    age=value.copy()
    age[np.isin(GROUPS,groups)]=0
    return list(map(int,groups)),age
@torch.inference_mode()
def run(m):
    model=json.loads((OUT/'frozen.json').read_text())['model']
    data=[]
    for seq in SCENES:
        folder=DEST/seq.replace('/','-');folder.mkdir(parents=True,exist_ok=True)
        F=Frames(m,seq)
        for raw in [97,351]:
            j=next(n for n,t in enumerate(F.writes) if t>=raw)
            ws=F.writes[j:j+8]; assert len(ws)==8
            ids=sorted(set(ws+[t+1 for t in ws]+[ws[-1]+2,ws[-1]+3]));GT=np.load(F.meta['gt'])[ids]
            gt_poses=None;native=[]
            for k in MODES:
                file=folder/f'{raw}_{k}.json'
                if k!='native' and file.is_file():data.append(json.loads(file.read_text()));continue
                s=F.stream(ws[0]);P=[];dd=[];log=[];age=np.zeros(576,int);real_age=age.copy();budget=0
                try:
                    for ix,i in enumerate(ids):
                        # Only scheduled commits there (possibly a further commit beyond intervention if stride <4).
                        cur=response(s.online(F.get(i),persistent=i in F.writes))
                        if k=='native':native.append(cur)
                        P.append(cur[0]);dd.append(differences(cur,native[ix]))
                        if i not in ws or k=='native':continue
                        prev=F.writes[F.writes.index(i)-1]
                        src,X=design(rgb(F.get(prev)),rgb(F.get(i)))
                        groups,age=selection(k,ws.index(i),i,age,src,model,X)
                        real_age=real_age[src]+1
                        real_age[np.isin(GROUPS,groups)]=0
                        edit=Write(s,src);edit.set(groups);del edit
                        log.append(dict(groups=groups,max=int(real_age.max()),mean=float(real_age.mean()),p95=float(np.quantile(real_age,.95))))
                        budget+=72*len(groups)
                finally:s.close()
                P=np.stack(P);dd=np.asarray(dd)
                if k=='native':gt_poses=P
                else: assert budget==1152
                pose=summarize_pose(P,GT,teacher_scale(gt_poses,GT),native_poses=gt_poses)
                row=dict(seq=seq,start=raw,mode=k,frames=ids,writes=ws,precise_patch_total=budget if k!='native' else 4608,loss=sequence_loss(dd[1:]),depth_pct=float(dd[1:,0].mean()),rot_deg=float(dd[1:,1].mean()),trans_pct=float(dd[1:,2].mean()),ate_m=pose['ate_common_m'],age_mean=np.mean([l['mean'] for l in log]).item() if log else 0.,max_age=max([l['max'] for l in log],default=0),age_trace=log)
                np.savez_compressed(file.with_suffix('.npz'),poses=P,teacher_difference=dd)
                put(file,row);data.append(row)
                print('lifetime',seq,raw,k,round(row['loss'],3),round(row['ate_m'],4),round(row['age_mean'],2),flush=True)
    file=DEST/'table.csv'
    with file.open('w') as fp:
        w=csv.DictWriter(fp,['seq','start','mode','precise_patch_total','loss','depth_pct','rot_deg','trans_pct','ate_m','age_mean','max_age'],extrasaction='ignore')
        w.writeheader();w.writerows(data)
    put(DEST/'complete.json',{'runs':len(data),'scenes':SCENES})
if __name__=='__main__':
    from lingbot_map2 import load_model
    torch.set_num_threads(2);cv2.setNumThreads(2);cv2.setRNGSeed(42);torch.manual_seed(42)
    w=ROOT/'weight/lingbot-map-v2-base-streaming'
    m=load_model(w/'model_weights.pt',config=w/'config.json',compile=False,depth=True,max_frames=1024)
    run(m)
