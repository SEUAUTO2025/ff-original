"""Fit equal-cost second-gap corrections with or without pose-derived channel weighting."""
import argparse
import json
import os
from pathlib import Path
import zlib

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from fit_rollout import CAL, ROLES, dataset, reduced_rank

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/lingbot_spatial_recompute/geometry_correct"
METHODS = ("euclid","pose","shuffle")
Q_DIM, RANK, Q_WEIGHT = 6, 32, 4.0
SHUFFLE_SEED = 75203


def scene_weight(clips):
    n_ds=len({c["dataset"] for c in clips})
    return {(c["dataset"],c["scene"]): 1/(n_ds*sum(z["dataset"]==c["dataset"] for z in clips)) for c in clips}


def scene_moments(d):
    # Pixel patch centers have zero mean/unit RMS on the complete 32x18 grid.
    i=d["patch_ids"].astype(int)
    u=(i%32-15.5)/np.sqrt((32**2-1)/12)
    v=(i//32-8.5)/np.sqrt((18**2-1)/12)
    basis=np.stack((np.ones_like(u),u,v,u*v),axis=-1)
    err=(d["y_native"][:,5:].astype(np.float32)-d["y_approx"][:,5:].astype(np.float32))
    moment=np.einsum("ntb,ntc->nbc",basis.astype(np.float32),err,optimize=True)/i.shape[1]
    r0=Rotation.from_matrix(d["pred_approx_c2w"][:,:3,:3])
    r1=Rotation.from_matrix(d["pred_native_c2w"][:,:3,:3])
    angle=(r0.inv()*r1).as_rotvec()
    return moment.astype(float),angle


def center(a):
    return a-a.mean(axis=0,keepdims=True)


def shuffle_order(n,key):
    rng=np.random.default_rng(np.random.SeedSequence([SHUFFLE_SEED,zlib.crc32("/".join(key).encode())]))
    if n<2:raise ValueError("At least two ordinary frames are required")
    index=np.arange(n)
    while True:
        p=rng.permutation(n)
        if np.all(p!=index):
            return p


def positive_sqrt_inverse(a,relative_ridge):
    values,axes=np.linalg.eigh(a)
    return (axes/np.sqrt(np.maximum(values,0.)+relative_ridge*max(float(values.mean()),1e-12)))@axes.T


def cross_moments(items,weights):
    cc=next(iter(items.values()))[0].shape[-1]
    xs=np.zeros(4); rr=np.zeros((3,3)); cross={k:np.zeros((4,cc,3)) for k in ("pose","shuffle")}
    for key,(m,r) in items.items():
        m,r=center(m),center(r)
        w=weights[key]/len(m)
        xs+=w*np.square(m).sum(axis=(0,2))/cc
        rr+=w*r.T@r
        for mode,labels in (("pose",r),("shuffle",r[shuffle_order(len(m),key)])):
            cross[mode]+=w*np.einsum("nbc,na->bca",m,labels,optimize=True)
    return xs,rr,cross


def learn_spaces(items,weights):
    xs,rr,cross=cross_moments(items,weights)
    scale=np.sqrt(np.maximum(xs,1e-20))
    white=positive_sqrt_inverse(rr,.001)
    spaces={}; singular={}
    for key in ("pose","shuffle"):
        # Each of the four spatial moments contributes three rotation coordinates.
        matrix=((cross[key]@white)/scale[:,None,None]).transpose(1,0,2).reshape(cross[key].shape[1],12)
        u,s,_=np.linalg.svd(matrix,full_matrices=False)
        q=u[:,:Q_DIM].copy()
        # Fix sign for reproducibility. Only QQ^T enters the objective.
        largest=np.argmax(np.abs(q),axis=0)
        signs=np.sign(q[largest,np.arange(q.shape[1])])
        q*=signs[None,:]
        spaces[key]=torch.from_numpy(q).float().contiguous()
        singular[key]=s.tolist()
    return spaces,singular,scale,white


def weighted_reduced_rank(xx,xy,q,rank=RANK,factor=Q_WEIGHT):
    # In output coordinates B=I+(sqrt(factor)-1) QQ^T, use standard RRR on YB.
    # Undo B on the right factor only. The returned matrices have ordinary runtime shapes.
    if q is None:
        return reduced_rank(xx,xy,rank)
    s=np.sqrt(factor)
    transformed=xy+(s-1)*(xy@q)@q.T
    l,r=reduced_rank(xx,transformed,rank)
    return l.contiguous(),(r+(1/s-1)*(r@q)@q.T).contiguous()


def spatial_cross_recovery(m,r,q,scale,white):
    t=(np.einsum("nbc,na->bca",center(m),center(r),optimize=True)/len(m))@white/scale[:,None,None]
    matrix=t.transpose(1,0,2).reshape(t.shape[1],12)
    energy=np.sum(matrix**2)
    return float(np.sum((q.T@matrix)**2)/max(energy,1e-16))


def check_simulation():
    rng=np.random.default_rng(19)
    m=rng.standard_normal((75,4,14)); r=rng.standard_normal((75,3))
    m[:,:,0:3]+=3*r[:,None,:]
    q,s,_,_=learn_spaces({("fake","a"):(m,r)},{("fake","a"):1.})
    assert s["pose"][0]>s["shuffle"][0] and torch.allclose(q["pose"].T@q["pose"],torch.eye(Q_DIM),atol=1e-5)
    x=torch.from_numpy(rng.standard_normal((200,10))).float(); y=torch.from_numpy(rng.standard_normal((200,14))).float()
    xx=x.T@x; xy=x.T@y
    l0,r0=reduced_rank(xx,xy,4)
    l1,r1=weighted_reduced_rank(xx,xy,q["pose"],4,1.)
    assert torch.allclose(l0@r0,l1@r1,rtol=1e-5,atol=1e-6)
    l2,r2=weighted_reduced_rank(xx,xy,q["pose"],4,4.)
    z=q["pose"]
    beta0=l0@r0; beta2=l2@r2
    ridge=.03*float(torch.diag(xx).mean())
    def obj(beta):
        err=y-x@beta
        return err.square().sum()+3*(err@z).square().sum()+ridge*(beta.square().sum()+3*(beta@z).square().sum())
    assert obj(beta2)<obj(beta0)
    print("Weighted reduced-rank objective and shuffled sign/rotation controls passed",flush=True)


def train():
    info=json.loads((CAL/"manifest.json").read_text())
    if info["resolution"]!=[512,288]:
        raise ValueError("Native grid required")
    tr=[c for c in info["clips"] if c["split"]=="train"]
    ck=[c for c in info["clips"] if c["split"]=="check"]
    keys=lambda cs: {(c["dataset"],c["scene"]) for c in cs}
    if len(tr)!=24 or len(ck)!=6 or keys(tr)&keys(ck):
        raise ValueError("Expected 24 disjoint fitting and six held-out scenes")
    if any(not(CAL/c["path"]).is_file() for c in tr+ck):
        raise FileNotFoundError("Calibration collection has not finished")
    weights=scene_weight(tr)
    items={};moments={}
    for c in tr:
        key=(c["dataset"],c["scene"])
        with np.load(CAL/c["path"]) as f:
            items[key]=scene_moments(f)
        x,targets=dataset(c)
        for role, span in ROLES.items():
            inp=x[:,span].flatten(0,1)
            y=targets["rollout"][:,span].flatten(0,1)
            if role not in moments:
                moments[role]=(torch.zeros(352,352),torch.zeros(352,1024))
            # Match the existing reference Euclidean fitter's scale and scene ordering.
            w=weights[key]*len({r["dataset"] for r in tr})/len(inp)
            a,b=moments[role]
            a.addmm_(inp.T,inp,alpha=w)
            b.addmm_(inp.T,y,alpha=w)
    spaces,singular,scale,white=learn_spaces(items,weights)
    parts={}
    for role,(xx,xy) in moments.items():
        identical=reduced_rank(xx,xy,RANK)
        for name in METHODS:
            parts[name,role]=weighted_reduced_rank(xx,xy,spaces[name]) if name!="euclid" and role=="patch" else identical
    check=[]
    q=spaces["pose"]
    for c in ck:
        key=c["dataset"],c["scene"]
        with np.load(CAL/c["path"]) as f:
            m,r=scene_moments(f)
        x,t=dataset(c)
        inp=x[:,5:]; target=t["rollout"][:,5:]
        d0=target.square().sum().item()
        # True pose Q is fixed from training and is shared by all check arms.
        dg=(target@q).square().sum().item()
        row=dict(dataset=key[0],scene=key[1],prior_base_fit=c["prior_base_fit"],
                 channels_pose_cross_capture={name:spatial_cross_recovery(m,r,sp.numpy(),scale,white) for name,sp in spaces.items()},
                 methods={})
        for name in METHODS:
            lft,rgt=parts[name,"patch"]
            err=target-(inp@lft)@rgt
            de=err.square().sum().item(); ge=(err@q).square().sum().item()
            row["methods"][name]=dict(
                all_channel_recovery=1-de/max(d0,1e-16),
                true_pose_subspace_recovery=1-ge/max(dg,1e-16),
                true_weighted_recovery=1-(de+3*ge)/max(d0+3*dg,1.e-16))
        check.append(row)
    summary={name:{k:float(np.mean([c["methods"][name][k] for c in check])) for k in check[0]["methods"][name]} for name in METHODS}
    cov_summary={name:float(np.mean([c["channels_pose_cross_capture"][name] for c in check])) for name in spaces}
    pair_overlap=float((spaces["pose"].T@spaces["shuffle"]).square().sum()/Q_DIM)
    info=dict(train_scenes=[c["dataset"]+"/"+c["scene"] for c in tr],check_scenes=[c["dataset"]+"/"+c["scene"] for c in ck],
              dims=dict(output_channels=1024,rank=RANK,geometry_subspace=Q_DIM,pose_dim=3),
              target="y_native-y_approx on student inputs; teacher prediction only. No GT used for fitting.",
              learning="Pose=log(R_approx^T R_native) signed in radians. Spatial moments (1,u,v,uv) of 72 stratified patch residuals have signed coordinates u and v standardized on the full 32x18 lattice. Center moments and pose within each training scene. Weight each source equally, scenes equally within source, then frames equally within scene. Normalize each moment by its training residual RMS, whiten pose across all training data with ridge 0.001 times mean eig. Build 1024x12 cross-covariance and keep six leading left singular vectors; fix column signs largest absolute component positive. Shuffle independently deranges pose frame identities inside each training scene with fixed seed; residuals and all marginals are identical. Penalize E^2+3||EQ||^2; fit output-whitened ridge 0.03 then return rank-32 factors in ordinary coordinates. Camera/register Euclidean corrections identical across all arms. The learned Q and pose are never evaluated at deployment. Check diagnostics center held-out trajectories only for post-hoc cross-covariance evaluation, not for fitting. Euclidean variation and Q-channel variance are feature-level proxies, not downstream camera scores.",
              train_pose_cov_spectra=singular,train_normalization_rms=scale.tolist(),train_pose_inverse_sqrt=white.tolist(),
              shuffle_seed=SHUFFLE_SEED,output_weight_multiplier=Q_WEIGHT,geometry_shuffle_subspace_overlap=pair_overlap,
              held_out_scene_mean=summary,held_out_pose_cross_capture=cov_summary,check_rows=check)
    OUT.mkdir(exist_ok=True,parents=True)
    p=OUT/"weights.tmp";torch.save(parts,p);p.replace(OUT/"weights.pt")
    p=OUT/"subspaces.tmp";torch.save(spaces,p);p.replace(OUT/"subspaces.pt")
    p=OUT/"audit.tmp";p.write_text(json.dumps(info,indent=2,allow_nan=False));p.replace(OUT/"audit.json")
    print(json.dumps(dict(held_out=summary,pose_cross_capture=cov_summary,overlap=pair_overlap),indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(int(os.environ.get("GEOMETRY_CPU_THREADS","2")))
    if args.self_test:check_simulation()
    else:train()
