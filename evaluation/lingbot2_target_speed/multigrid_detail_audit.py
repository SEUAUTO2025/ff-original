"""CPU upper-bound experiment for current-ray lifting with real committed feature fields."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from multigrid_trunk import RayGrid
from lingbot_map2.aggregator.base import Aggregator,finish_global,unpack_tokens
from lingbot_map2.aggregator.stream import prepare_global
from lingbot_map2.utils.load_fn import load_images


def backbone(root):
    with torch.device('meta'):
        agg=Aggregator()
    blob=torch.load(root/'weight/lingbot-map-v2-base-streaming/model_weights.pt',
                    weights_only=True,mmap=True,map_location='cpu')
    blob=blob.get('model',blob)
    agg.load_state_dict({k[11:]:v for k,v in blob.items() if k.startswith('aggregator.')},assign=True)
    from lingbot_map2.layers.rope import WanRotaryPosEmbed
    agg.rope3d=WanRotaryPosEmbed(64,(1024,32,32),spatial_normalize_coords='max')
    agg._resnet_mean=torch.tensor([.485,.456,.406]).view(1,1,3,1,1)
    agg._resnet_std=torch.tensor([.229,.224,.225]).view_as(agg._resnet_mean)
    agg.patch_embed.rope_embed._init_weights()
    return agg.eval()


def features(agg, images, start, history):
    n=images.shape[1]
    grid={};prefix=[]
    tokens,spatial,temporal=agg.embed(images,start)
    for layer,b in enumerate(agg.global_blocks):
        if layer==5:
            grid['entry']=tokens[:,-1:].clone()
        p=tokens.shape[-2]
        local=agg.frame_blocks[layer](tokens.reshape(n,p,-1),pos=spatial).reshape(1,n,p,-1)
        packed,q,k,v=prepare_global(b,local,temporal)
        if history:
            oldk,oldv=history[layer]
            k=torch.cat((oldk,k),dim=2);v=torch.cat((oldv,v),dim=2)
        else:
            prefix.append((k,v))
        output=F.scaled_dot_product_attention(q,k,v)[0].transpose(0,1)
        tokens=unpack_tokens(finish_global(b,packed,output),n,p,5)
        if layer in (11,17,20):
            grid[layer]=tokens[:,-1:].clone()
    return grid,prefix


def make_lle(grid,fine,coarse):
    # Ridge affine coordinates predict fine changes from the three independent coarse-node slopes.
    values=coarse[0,0,5:,::8].float()[grid.neighbour]
    prior=(values*grid.weights[:,:,None]).sum(1,keepdim=True)
    centered=values-values.mean(1,keepdim=True)
    source=fine[0,0,5:,::8].float()-prior[:,0]
    gram=centered@centered.transpose(1,2)
    reg=gram.diagonal(dim1=1,dim2=2).mean(1,keepdim=True).clamp_min(1.e-5)*.2
    rhs=centered@source[:,:,None]
    correction=torch.linalg.solve(gram+reg[:,:,None]*torch.eye(4,device=fine.device),rhs)[:,:,0]
    weights=grid.weights+correction
    weights=weights-weights.mean(1,keepdim=True)+.25
    weights[grid.index[5:]-5]=grid.weights[grid.index[5:]-5]
    return weights


def scores(current,previous,grid,scene,offset):
    start=current['entry']; ref=previous['entry']
    coarse=start.index_select(2,grid.index);refcoarse=ref.index_select(2,grid.index)
    weights=grid.coefficients(start,coarse,True)
    histw=grid.coefficients(ref,refcoarse,True)
    q=F.normalize(start[0,0,5:,::16].float(),dim=-1)
    k=F.normalize(ref[0,0,5:,::16].float(),dim=-1).bfloat16().float()
    y,x=torch.meshgrid(torch.arange(grid.h),torch.arange(grid.w),indexing='ij')
    xy=torch.stack((y.flatten(),x.flatten()),dim=1)
    distance=(xy[:,None]-xy[None]).float()
    cosine=q@k.T
    sim=(cosine-.012*distance.square().sum(-1)).masked_fill(distance.abs().amax(-1)>2,-100)
    idx=sim.argmax(1)
    ray=torch.arange(len(q))
    mask=torch.ones(len(q));mask[grid.index[5:]-5]=0
    confidence=((cosine[ray,idx]-.4)/.5).clamp(0,1)*mask
    lle=make_lle(grid,start,coarse)
    px=start[0,0,5:].float()
    cx=coarse[0,0,5:].float()
    local=torch.zeros(len(px),len(cx)).scatter_add_(1,grid.neighbour,lle)
    dx=px-local@cx
    proj=cx-cx.mean(0)
    gram=proj@proj.T / proj.shape[1]
    reg=gram.diagonal().mean().clamp_min(1.e-6)
    query=dx@proj.T / proj.shape[1]
    affine={}
    for ridge in (.02,.15,.6):
        extra=torch.linalg.solve(gram+ridge*reg*torch.eye(len(cx)),query.T).T
        # End and start are centered on their respective coarse fields.
        affine[ridge]=local+extra-extra.mean(1,keepdim=True)
    rows=[]
    for layer in (11,17,20):
        end=current[layer]; rcend=previous[layer]
        restricted=end.index_select(2,grid.index)
        def lift(weights):
            return grid.lift(start,coarse,restricted,weights,True)[0,0,5:].float()
        goal=end[0,0,5:].float()
        guided=lift(weights)
        base=grid.lift(ref,refcoarse,rcend.index_select(2,grid.index),histw,True)
        detail=(rcend-base)[0,0,5:].float()
        static=((cosine.diag()-.4)/.5).clamp(0,1)*mask
        sims=[('bilinear',lift(grid.weights)),('guided',guided),('affine',lift(lle)),
             ('static',guided+detail*static[:,None]),('track',guided+detail[idx]*confidence[:,None])]
        cy=restricted[0,0,5:].float()
        for ridge,kernel in affine.items():
            sims.extend([(f'kernel{ridge}_residual',px+kernel@(cy-cx)),(f'kernel{ridge}_value',kernel@cy)])
        for mode,pred in sims:
            rows.append(dict(scene=scene,offset=offset,layer=layer,mode=mode,
                             relative_rmse=float((goal-pred).square().mean().sqrt()/goal.square().mean().sqrt()),
                             cosine=float(F.cosine_similarity(pred,goal,dim=1).mean())))
    return rows


@torch.inference_mode()
def main():
    root=Path(__file__).resolve().parents[2]
    torch.set_num_threads(4)
    agg=backbone(root);grid=RayGrid(18,32,2,2,'cpu')
    result=[]
    dst=root/'outputs/lingbot2_internal_compute/multigrid_feature_oracle.json'
    for scene,first in [('7scenes/office',256),('kitti/09',640)]:
        manifest=root/'evaluation/lingbot2_vs_abot_20261130/data'/scene/'manifest.json'
        paths=json.loads(manifest.read_text())['images']
        with torch.autocast('cpu',dtype=torch.bfloat16):
            previous,history=features(agg,load_images(paths[first-7:first+1]),0,None)
            for offset in (1,3):
                current,_=features(agg,load_images([paths[first+offset]]),8,history)
                with torch.autocast('cpu',enabled=False):
                    result+=scores(current,previous,grid,scene,offset)
                dst.write_text(json.dumps(dict(caveat='Conditional exact coarse nodes, native CPU BF16, eight-frame prefix and read',rows=result),indent=2))
                print(scene,offset,result[-1],flush=True)

if __name__=='__main__':main()
