"""CPU sanity checks on real inputs: registration parity, projection/intrinsics and motion sign."""
import sys
from pathlib import Path
import numpy as np
import ast
from PIL import Image
from data_geometry import ROOT, T_RGB_FROM_DEPTH, open_sequence, registered_native_depth, cover_transform

# The full scorer imports plotting and pointcloud packages not used in the GPU environment.
scorer = ROOT/"evaluation/lingbot2_vs_abot_20261130/score.py"
reference = next(n for n in ast.parse(scorer.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=="registered_depth")
ns = {"np":np,"Image":Image}
exec(compile(ast.Module([reference],type_ignores=[]), str(scorer), "exec"),ns)
registered_depth = ns["registered_depth"]


def reprojection_test(seq, i, j, sign):
    a,b = seq.frame(i),seq.frame(j)
    h,w = a.depth.shape
    v,u = np.mgrid[4:h-4:4,4:w-4:4]
    z = a.depth[v,u]
    rays = np.stack((u,v,np.ones_like(u)),-1) @ np.linalg.inv(a.K).T
    T = np.linalg.solve(b.c2w,a.c2w)
    if sign == -1: T = np.linalg.inv(T)
    if sign == 0: T = np.eye(4)
    pts = rays * z[...,None]; new = pts@T[:3,:3].T + T[:3,3]
    good = (z>0)&(new[...,2]>0)
    proj = new@b.K.T
    uv = np.rint(proj[...,:2]/np.maximum(proj[...,2:],1e-12)).astype(np.int64)
    good &= (uv[...,0]>=0)&(uv[...,0]<w)&(uv[...,1]>=0)&(uv[...,1]<h)
    target = b.depth[uv[...,1].clip(0,h-1),uv[...,0].clip(0,w-1)]
    good &= target>0
    return np.median(abs(new[...,2][good]/target[good]-1))


if __name__ == '__main__':
    s = open_sequence('7scenes/chess_seq-03')
    a = s.frame(64)
    raw = a.image_path.with_name(a.image_path.name.replace('.color.png','.depth.png'))
    ours = registered_native_depth(raw)
    ref = registered_depth(raw)
    delta = abs(ours-ref)
    assert delta.max() < .0011 and (delta>.00001).mean()<.0001, (delta.max(), (delta>.00001).mean())
    raw_c2w = np.load(ROOT/'outputs/lingbot2_internal_compute/inputs/data/7scenes/chess_seq-03/gt.npy')[64]
    np.testing.assert_allclose(a.c2w @ T_RGB_FROM_DEPTH,raw_c2w,atol=1e-7)
    # Check crop geometry using a color-space coordinate ramp through actual model preprocessing.
    sys.path.insert(0,str(ROOT/'baseline/lingbot-map-v2'))
    from lingbot_map2.utils.load_fn import cover_resize
    Y,X=np.indices((480,640));xy=np.stack((X,Y),-1).astype('float32')
    actual=cover_resize(xy,(512,288))
    v,u=np.indices((288,512)); uv=np.stack((u,v,np.ones_like(u)),-1) @ np.linalg.inv(cover_transform((480,640))).T
    err=np.max(abs(actual-uv[...,:2]))
    assert err < .1, err  # INTER_AREA discretizes finite input pixel footprints.
    checks=[]
    for scene, i, j in [('7scenes/chess_seq-03',64,70),('7scenes/fire_seq-03',40,48),('7scenes/stairs',120,128)]:
        seq=open_sequence(scene)
        row=np.array([reprojection_test(seq,i,j,k) for k in (1,0,-1)])
        print(f'{scene} {i}->{j}: median relative depth disagreement [correct, static, reversed] = {row.round(5)}')
        checks.append(row)
    med=np.median(checks,axis=0)
    assert med[0]<med[1] and med[0]<med[2], med
    print(f'RGB registration vs scorer: max diff {delta.max():.6g} m, RGB crop max ramp discrepancy {err:.3f} px; PASS')
