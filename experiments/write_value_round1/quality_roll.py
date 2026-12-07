"""Repeated causal cache edits and actual next-frame readouts with unchanged original writer positions."""
import csv
import json
import sys
import numpy as np
from quality import ROOT, OUT, TEST, Frames, Write, response, differences, design, rgb, chosen, put, sequence_loss
sys.path.insert(0,str(ROOT/'experiments/key4_refresh_value'))
from metrics import teacher_scale, summarize_pose

def run(model,est):
    dest=OUT/'rollout';dest.mkdir(exist_ok=True)
    metrics=[]
    for seq in TEST:
        F=Frames(model,seq)
        idx=next(j for j,t in enumerate(F.writes) if t>=127)
        writes=F.writes[idx:idx+5]
        start,end=writes[0],writes[-1]+3
        ids=list(range(start,end+1))
        gt=np.load(F.meta['gt'])[ids]
        gtposes=[];teacher=[]
        for pol in ['native','none','random0','random1','random2','uniform','flow_error','position','future']:
            file=dest/(seq.replace('/','-')+'_'+pol+'.json')
            if file.exists() and pol!='native':
                metrics.append(json.loads(file.read_text()));continue
            s=F.stream(start);poses=[];diff=[];sel=[]
            try:
                for i in ids:
                    persistent=i in F.writes
                    a=response(s.online(F.get(i),persistent=persistent))
                    if pol=='native':
                        teacher.append(a)
                    poses.append(a[0]);diff.append(differences(a,teacher[i-start]))
                    if i in writes and pol!='native':
                        prev=F.writes[F.writes.index(i)-1]
                        mapping,X=design(rgb(F.get(prev)),rgb(F.get(i)))
                        groups=np.array([],dtype=int) if pol=='none' else chosen(X,pol,est,seed=i)
                        edit=Write(s,mapping);edit.set(groups);del edit
                        sel.append(groups.tolist())
            finally:s.close()
            P=np.stack(poses)
            if pol=='native':gtposes=P
            diff=np.asarray(diff)
            q=summarize_pose(P,gt,teacher_scale(gtposes,gt),native_poses=gtposes)
            row=dict(seq=seq,policy=pol,n=len(P),writes=writes,selected=sel,
                     loss=sequence_loss(diff[1:]),diff=diff.mean(0).tolist(),
                     depth_pct_future=float(diff[1:,0].mean()),rotation_degrees_future=float(diff[1:,1].mean()),
                     translation_depth_pct_future=float(diff[1:,2].mean()),**q)
            np.savez_compressed(file.with_suffix('.npz'),poses=P,difference=diff,raw_frame=ids)
            put(file,row);metrics.append(row)
            print('repeat_write',seq,pol,'depth/rot/tr',np.round(diff[1:].mean(0),3),'ATE',round(q['ate_common_m'],4),flush=True)
    with (OUT/'rollouts.csv').open('w') as fp:
        ks=['seq','policy','n','loss','depth_pct_future','rotation_degrees_future','translation_depth_pct_future','ate_common_m','rpe_rotation_deg','rpe_translation_m']
        wr=csv.DictWriter(fp,ks,extrasaction='ignore');wr.writeheader();wr.writerows(metrics)
    report()

def report():
    files=list((OUT/'unseen').glob('*/*.json'))
    S={};rows=[]
    for f in files:
        d=json.loads(f.read_text())
        for k,v in d['policies'].items():
            ar=np.array(v['diff'])
            rows.append(dict(seq=d['seq'],frame=d['frame'],mode=k,loss=v['loss'],depth_pct=np.mean(ar[:,0]),rot_deg=np.mean(ar[:,1]),trans_depth_pct=np.mean(ar[:,2])))
    with (OUT/'unseen.csv').open('w') as fp:
        wr=csv.DictWriter(fp,rows[0]);wr.writeheader();wr.writerows(rows)
    for seq in TEST:
        r=[a for a in rows if a['seq']==seq]
        S[seq]={k:[float(np.mean([v[m] for v in r if (v['mode'].startswith('random') if k=='random_mean' else v['mode']==k)])) for m in ('loss','depth_pct','rot_deg','trans_depth_pct')] for k in ('random_mean','flow_error','uniform','position','future','single_tile_oracle')}
    put(OUT/'unseen_summary.json',S)
