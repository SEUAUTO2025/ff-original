"""CPU-only factorial tracker diagnostic, using sparse archived native LingBot depth.
Every 12th frame and every failed match receives a native geometry refresh; every
fourth successful match promotes its geometry as a new reference. Compare native
anchor corner acquisition, depth-support gating, and the same gating plus tracks.
No model runs. New-reference density and the published cache are not timed here.
"""
from check_landmarks import ROOT, OUT, json, torch, np, cv2, Image, TrackingStream, estimate, install_landmark_capture, refine_anchor, cover_resize, SimpleNamespace, splat, grayscale, Rotation
import sys
sys.path.insert(0,str(ROOT/'experiments/key4_refresh_value'))
from metrics import _alignment,summarize_pose
from pathlib import Path

def dataset(p):
    meta=json.loads((p/'meta.json').read_text());m=json.loads(Path(meta['manifest']).read_text())
    z=np.load(p/'depth_samples.npz');ids=z['ids']
    raw=np.load(p/'poses.npy')
    gt=np.load(m['gt'])[ids]
    frames=[]
    for i in ids:
        with Image.open(m['images'][i]) as im:
            rgb=cover_resize(np.asarray(im.convert('RGB'),np.float32),(512,288))
        frames.append((torch.from_numpy(rgb).permute(2,0,1)[None,None]/255.,i))
    return meta['sequence'],frames,raw,z['depth'],z['intrinsics'],z['confidence'],gt

def rollout(data,variant):
    name,frames,raw,depth,intrin,conf,gt=data
    ss=SimpleNamespace(output_device='cpu',rays=None,estimate=estimate);capture=variant!='redetect'
    if capture:install_landmark_capture(ss)
    predposes=[]; nfail=nanchor=nt=nn=0; alldep=[]
    for j,(fr,i) in enumerate(frames):
        gray=grayscale(fr);d=None
        if j%12:
            old=ss.anchor;cv2.setRNGSeed(42)
            T=ss.estimate(old['gray'],gray,old['corners'],old['xyz'],old['k'])
            if T is not None:
                d,c,cover=splat(old['point'],old['conf'],old['K'],288,512,torch.from_numpy(T),old['depth'])
                if cover<.8:d=None
            if d is None:nfail+=1
        native=d is None
        if native:
            pose=raw[j];K=torch.from_numpy(intrin[j]).float()
            d=torch.from_numpy(cv2.resize(depth[j].astype(np.float32),(512,288),interpolation=cv2.INTER_LINEAR))
            c=torch.from_numpy(cv2.resize(conf[j].astype(np.float32),(512,288),interpolation=cv2.INTER_LINEAR))
        else:
            pose=old['c2w'] @ np.linalg.inv(T);K=old['K']
        pred=dict(poses_c2w=torch.from_numpy(pose)[None],depth=d[None],depth_conf=c[None],intrinsics=K[None],pose_enc=torch.zeros(1,9))
        if native or j%4==0:
            TrackingStream.anchor_update(ss,fr,pred)
            if not native and capture:
                q=refine_anchor(ss,old,pose,ss.anchor['gray'],carry_tracks=variant=='carry')
                nt+=q['carried'];nn+=q['new_supported'];nanchor+=1
        predposes.append(pose)
        sampled=d[4::8,4::8].numpy()
        alldep.append(float(np.mean(np.abs(sampled-depth[j])/np.maximum(depth[j],1e-6))))
    P=np.stack(predposes);scale=_alignment(raw,gt)[0]
    pose=summarize_pose(P,gt,scale,native_poses=raw)
    return dict(sequence=name,method=variant,n=len(frames),fallback=nfail,native=int(np.ceil(len(frames)/12))+nfail,
        match_anchor_updates=nanchor,mean_carried=nt/nanchor if nanchor else None,mean_new=nn/nanchor if nanchor else None,
        ate_m=pose['ate_common_m'],rpe_rotation_deg=pose['rpe_rotation_deg'],rpe_translation_m=pose['rpe_translation_m'],
        same_native_depth_absrel_pct=100*np.mean(alldep),position_vs_teacher_rmse_m=float(scale*np.sqrt(np.mean(np.sum((raw[:,:3,3]-P[:,:3,3])**2,axis=1)))))
if __name__=='__main__':
    rows=[]
    for path in sorted((ROOT/'outputs/lingbot_block_geometry/runs/clips/native').glob('*/*/depth_samples.npz')):
        d=dataset(path.parent)
        for variant in ['redetect','support_only','carry']:
            r=rollout(d,variant);rows.append(r);print(r['sequence'],variant,'falls',r['fallback'],'ATE',round(r['ate_m'],3),'dpose',round(r['position_vs_teacher_rmse_m'],4),'rot',round(r['rpe_rotation_deg'],3),flush=True)
        temp=OUT/'landmark_neural.partial';temp.write_text(json.dumps(rows,indent=2));temp.replace(OUT/'landmark_neural.json')
