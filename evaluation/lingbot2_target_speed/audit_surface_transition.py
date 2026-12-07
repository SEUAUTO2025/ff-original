"""Analytic camera/plane projections and dense stage-transport contract tests on CPU."""
import json
from pathlib import Path
import torch
from torch.nn import functional as F
import differential
from surface_transition import CameraRoute,SurfaceTransition

def create(direction):
    hw=(12,16); H,W=(96,128)
    return CameraRoute(hw,(H,W),torch.device('cpu'),direction)

def observe(route,positions,depth=2.,persistent=True):
    H,W=route.public
    p=torch.eye(4).repeat(len(positions),1,1)
    p[:,0,3]=torch.tensor(positions)
    K=torch.tensor([[float(W),0,W/2-.5],[0.,float(H),H/2-.5],[0,0,1]]).repeat(len(positions),1,1)
    pred={'poses_c2w':p,'intrinsics':K,'depth':torch.full((len(positions),H,W,1),float(depth))}
    route.observe(pred,persistent)

def main():
    torch.set_num_threads(1);torch.manual_seed(22)
    physical=create(1.);identity=create(0.);wrong=create(-1.)
    results={}
    for r in [physical,identity,wrong]:
        observe(r,[-.125,0.])
    gw,vw=physical.propose();gi,vi=identity.propose();gb,vb=wrong.propose()
    assert torch.equal(vw,vi)
    expected=1/16
    for name,grid,mask,sign,route in [('physical',gw,vw,1,physical),('identity',gi,vi,0,identity),('reversed',gb,vb,-1,wrong)]:
        uv=((grid[0]+1)*.5).reshape(-1,2)
        error=((uv[mask]-route.uv.T[mask])-torch.tensor([sign*expected,0.])).abs().max().item()
        assert error<2e-6,(name,error)
        results[name+'_coordinate_error']=error
    assert 0<vw.sum()<vw.numel()
    results['rays_outside_or_without_depth']=int((~vw).sum())
    inconsistent=create(1.);observe(inconsistent,[0.,0.],depth=1.)
    observe(inconsistent,[0.],depth=2.,persistent=False)
    assert not inconsistent.propose()[1].any()
    results['inconsistent_depth_all_rejected']=True

    r=create(1.);observe(r,[0.,0.]);grid,good=r.propose()
    assert good.all()
    maps=torch.load(differential.DEFAULT_MAP,map_location='cpu',weights_only=True)
    a,b=5,10
    weights={a:[maps[a,b,role,'temporal'] for role in differential.ROLES]}
    absolute={a:maps[a,b,'patch','absolute']}
    obj=SurfaceTransition([(a,b)],weights,absolute,r.hw)
    P=len(good)+5
    x0=torch.randn(1,1,P,1024); y0=x0+.5*torch.randn_like(x0); x=x0+.2*torch.randn_like(x0)
    obj.begin(a,x0);obj.finish(b,y0)
    obj.route=(grid,good)
    out=obj.predict(a,x)
    base=differential.contract(x,x0[...,::4],y0-x0,weights[a],temporal=True)
    err=(base-out).square().mean().sqrt().item()
    assert err<2e-6,err
    results['stationary_temporal_equivalence_rmse']=err
    obj.route=(gw,vw)
    warped=obj.predict(a,x)
    assert torch.equal(warped[...,:5,:],out[...,:5,:])
    results['specials_identical_across_nonzero_warp']=True
    obj.route=(gw,torch.zeros_like(vw))
    invalid=obj.predict(a,x)
    aw=[*weights[a][:2],absolute[a]]
    absref=differential.contract(x,x0[...,::4],y0-x0,aw,temporal=False)
    assert (absref[...,5:,:]-invalid[...,5:,:]).abs().max()<2e-6
    results['invalid_patch_absolute_equivalent']=True
    # The horizontal plane motion is one whole donor patch, so tensor gather is an independent ground truth.
    h,w=r.hw
    ids=torch.arange(h*w).reshape(h,w).roll(-1,dims=1).flatten()
    old=x0[...,5:,::4][:,:,ids]; delta=(y0-x0)[...,5:,:][:,:,ids]
    design=differential.design_all_roles(x);refdesign=differential.design_all_roles(x0)
    patch_input=torch.cat((design[...,5:,:256]-old,design[...,5:,256:]-refdesign[...,:1,256:]),-1)
    left,right=weights[a][2]
    ref=x[...,5:,:]+(patch_input@left)@right+delta
    error=(warped[...,5:,:][:,:,vw]-ref[:,:,vw]).square().mean().sqrt().item()
    results['analytic_integer_shift_gather_rmse']=error
    assert error<3e-6,error
    save=differential.ROOT/'outputs/lingbot2_differential/surface_transition_audit.json'
    save.write_text(json.dumps(results,indent=2));print(results)

if __name__=='__main__':main()
