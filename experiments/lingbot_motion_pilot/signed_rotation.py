"""Fixed-state joint sign/magnitude intervention on three real monocular RGB frames.

A 3D rotation is exactly an image homography for both near and far static surfaces
in the pinhole camera, without depth. Reflection extrapolates the image borders;
metrics exclude a 2-patch border, but backbone global context can still see padding.
Teacher outputs are used only for this offline operator test.
"""
from pathlib import Path
import json, math, time
import numpy as np
import torch
import torch.nn.functional as F
from data_geometry import open_sequence
from model_probe import ROOT, Probe, load_probe_model

OUT = ROOT/'outputs/lingbot_motion_pilot/signed_rotation.json'
SPEC = [('chess_seq-03',80),('fire_seq-03',128),('pumpkin_seq-07',176)]
THETA = 0.75


def sample(src, K, theta, stride, padding='reflection'):
    """Sample source tensor into virtual camera rotated +theta around its local Y.

    For each target pixel p, source sampling pixel is K R_y(theta) K^-1 p.
    When sampling between patch lattices we use actual stride-16 patch centers.
    """
    B,C,h,w=src.shape
    a=math.radians(theta); co,si=math.cos(a),math.sin(a)
    R=np.array([[co,0,si],[0,1,0],[-si,0,co]],dtype=np.float64)
    H=torch.as_tensor(K@R@np.linalg.inv(K),device=src.device,dtype=torch.float64)
    yy,xx=torch.meshgrid(torch.arange(h,device=src.device,dtype=torch.float64),
                         torch.arange(w,device=src.device,dtype=torch.float64),indexing='ij')
    xy=torch.stack(((xx+.5)*stride-.5,(yy+.5)*stride-.5,torch.ones_like(xx)),-1)@H.T
    u=(xy[...,:2]/xy[...,2:]+.5)/stride
    grid=(2*u/u.new_tensor([w,h])-1).float()[None]
    return F.grid_sample(src.float(),grid,padding_mode=padding,align_corners=False)

def features(rec):
    return (rec.exit[5:].float()-rec.entry[5:].float()).view(*rec.hw,-1).permute(2,0,1)[None]

def vals(d):
    flat=lambda x:x[...,2:-2,2:-2].float().reshape(-1)
    x={a:flat(v) for a,v in d.items()}
    p,m,P,M=x[THETA],x[-THETA],x[2*THETA],x[-2*THETA]
    v=p-m  # 2*theta times the symmetric finite-difference slope
    err=lambda k:float(((k*k).mean()).sqrt())
    den=err(torch.cat([P,M]))
    cosine=lambda x,y:float(F.cosine_similarity(x,y,dim=0))
    return dict(anti_cosine=cosine(p,-m),positive_vs_negative_cosine=cosine(p,m),
                odd_energy_share=float((p-m).square().sum()/(2*(p.square().sum()+m.square().sum()))),
                signed_2x_rel_rmse=err(torch.cat([P-v,M+v]))/den,
                reversed_2x_rel_rmse=err(torch.cat([P+v,M-v]))/den,
                no_correction_2x_rel_rmse=1.,
                true_plus_minus_rms=float(np.mean([err(p),err(m)])),
                true_double_plus_minus_rms=den)

@torch.inference_mode()
def main():
    torch.set_num_threads(3); torch.manual_seed(42)
    out=dict(angle_deg=THETA,double_angle_deg=2*THETA,padding='reflection',border_patches=2,
             intervened_span='global+frame pairs 5..10 inclusive',fixed_history=True,
             method='scored teacher layer updates after geometric re-alignment; signed central finite differences. interpolation-adjusted metric subtracts roundtrip-interpolated reference representation per angle; not proof of SE(3) or 3D specificity.')
    rows=[]
    model=load_probe_model()
    for name,index in SPEC:
        seq=open_sequence('7scenes/'+name)
        g=seq.frame(index)
        with Probe(model) as p:
            # Same frozen history for 0, ±theta, ±2theta, and same-image blur control.
            for path in seq.images[index-8:index]:
                p.teacher(path,persistent=True)
            rgb=model.prepare(str(g.image_path)).to(model.device)[0]
            def forward(rgb):
                rec,_=p.teacher(rgb,persistent=False)
                return features(rec)
            ref=forward(rgb)
            raw, adjusted={},{}
            for a in [THETA,-THETA,2*THETA,-2*THETA]:
                virtual=sample(rgb,g.K,a,1).clamp(0,1)
                response=forward(virtual)
                aligned=sample(response,g.K,-a,16)
                raw[a]=aligned-ref
                adjusted[a]=aligned-sample(sample(ref,g.K,a,16),g.K,-a,16)
            roundtrip=sample(sample(rgb,g.K,THETA,1),g.K,-THETA,1).clamp(0,1)
            blur=forward(roundtrip)-ref
            zero=forward(rgb)-ref
            r1,r2=vals(raw),vals(adjusted)
            rms=lambda x:float(x[...,2:-2,2:-2].square().mean().sqrt())
            rows.append(dict(scene=name,index=index,unaltered_replay_max=float(zero.abs().max()),
                             zero_motion_image_roundtrip_rms=rms(blur),
                             raw=r1,latent_interp_adjusted=r2))
            print(name,index,r1,r2,flush=True)
        out.update(completed=len(rows),rows=rows)
        OUT.parent.mkdir(exist_ok=True,parents=True)
        tmp=OUT.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2));tmp.replace(OUT)
    out['means']={k:{m:np.mean([row[k][m] for row in rows]) for m in rows[0][k]} for k in ['raw','latent_interp_adjusted']}
    out['zero_motion_image_roundtrip_rms_mean']=np.mean([r['zero_motion_image_roundtrip_rms'] for r in rows])
    tmp=OUT.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2));tmp.replace(OUT)
if __name__=='__main__':main()
