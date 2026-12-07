"""Compare paired genuine frozen camera predictions after a real eight-frame prefix (CPU)."""
import json,math
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from differential import DEFAULT_MAP,Differential,ROLES,SCHEDULES
from gauge_path import GaugePath,prepare_pair,finish_pair
from functools import partial
from multigrid_detail_audit import backbone
from anchor_mass_audit import heads
from lingbot_map2.aggregator.base import unpack_tokens,finish_global
from lingbot_map2.aggregator.stream import prepare_global
from lingbot_map2.utils.load_fn import load_images
from lingbot_map2.utils.pose_enc import decode_predictions


class Reference:
    def __init__(self):
        self.kv=[]
    def plan(self,pool):
        pass
    def run(self,pool,layer,q):
        k,v=self.kv[layer]
        with torch.autocast('cpu',enabled=False):
            logits=q.float()@k.float().transpose(-2,-1)/math.sqrt(q.shape[-1])
            out=(logits.softmax(-1)@v.float()).to(q.dtype)
        return out.transpose(1,2).reshape(-1,q.shape[1],q.shape[3]),logits.logsumexp(-1).transpose(1,2).reshape(-1,q.shape[1])/math.log(2)


def forward(agg,camera,images,ref,bank,transfer,mode,oracle=None):
    prefix=bank is None;T=images.shape[1]
    with torch.autocast('cpu',dtype=torch.bfloat16):
        tokens,spatial,temporal=agg.embed(images,0 if prefix else 8)
        n=tokens.shape[-2]
        for i,block in enumerate(agg.global_blocks):
            if prefix:
                transfer.begin(i,tokens)
            elif i in transfer.skipped and mode!='native':
                use_base=mode in ('base','special_oracle','patch_oracle')
                tokens=(transfer.base if use_base else transfer).predict(i,tokens)
                if mode in ('special_oracle','patch_oracle') and i in transfer.base.ends:
                    teacher=oracle[i]
                    tokens=(torch.cat((teacher[:,:,:5],tokens[:,:,5:]),2) if mode=='special_oracle'
                            else torch.cat((tokens[:,:,:5],teacher[:,:,5:]),2))
                continue
            local=agg.frame_blocks[i](tokens.reshape(T,n,-1),pos=spatial).reshape(1,T,n,-1)
            packed,q,k,v=prepare_global(block,local,temporal)
            if prefix:
                ref.kv.append((k,v))
            else:
                k0,v0=ref.kv[i]
                k,v=torch.cat((k0,k),2),torch.cat((v0,v),2)
            output=F.scaled_dot_product_attention(q,k,v)[0].transpose(0,1)
            tokens=unpack_tokens(finish_global(block,packed,output),T,n,5)
            if prefix: transfer.finish(i,tokens)
            elif mode=='native' and i in transfer.base.ends:
                oracle[i]=tokens.clone()
    features=torch.cat((local,tokens),-1)
    poses,C=camera(features.float(),bank)
    decoded=decode_predictions(dict(pose_enc=poses),images.shape[-2:])
    return C if prefix else torch.from_numpy(decoded['poses_c2w']).reshape(4,4)


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    root=Path(__file__).resolve().parents[2]
    agg=backbone(root);camera,_=heads(root)
    maps=torch.load(DEFAULT_MAP,map_location='cpu',weights_only=True)
    spans=SCHEDULES['all']
    ws={a:[tuple(v.to(torch.bfloat16) for v in maps[a,b,r,'temporal']) for r in ROLES] for a,b in spans}
    ops={i:(partial(prepare_pair,agg.frame_blocks[i],agg.global_blocks[i]),partial(finish_pair,agg.global_blocks[i]))
         for a,b in spans for i in range(a,b+1)}
    owner=SimpleNamespace(device=torch.device('cpu'),_native=SimpleNamespace(aggregator=agg))
    stream=SimpleNamespace(owner=owner,low_hw=(256,448),_count=8,_paged=None)
    rows=[]
    for scene,start in [('kitti/09',640),('7scenes/office',256),('7scenes/stairs',128)]:
        paths=json.loads((root/'evaluation/lingbot2_vs_abot_20261130/data'/scene/'manifest.json').read_text())['images']
        load=lambda p:F.interpolate(load_images(p)[0],(256,448),mode='bilinear',antialias=True,align_corners=False)[None]
        base=Differential(spans,'temporal',ws,equal_cost=True)
        ref=Reference();t=GaugePath(stream,base,True,ops);t.history=ref
        bank=forward(agg,camera,load(paths[start-7:start+1]),ref,None,t,'prefix')
        for dt in (1,4,12):
            rgb=load([paths[start+dt]])
            poses={};oracle={}
            for mode in ('native','base','control','write','special_oracle','patch_oracle'):
                t.commit_special=mode=='write'
                poses[mode]=forward(agg,camera,rgb,ref,bank,t,mode,oracle)
            assert torch.equal(poses['base'],poses['control']), 'Control changed baseline predictions'
            for mode in ('base','write','special_oracle','patch_oracle'):
                pose,goal=poses[mode],poses['native']
                R=pose[:3,:3]@goal[:3,:3].T
                angle=torch.rad2deg(torch.acos(((R.trace()-1)/2).clamp(-1.,1.)))
                rows.append(dict(scene=scene,offset=dt,mode=mode,camera_angle=float(angle),
                                 camera_center=float(torch.norm(pose[:3,3]-goal[:3,3]))))
            print(scene,dt,rows[-2:],flush=True)
            (root/'outputs/lingbot2_internal_compute/gauge_path_audit.json').write_text(json.dumps(
                dict(scope='Match against native low-448 frozen outputs with eight-frame prefix; no GT, no intervening commits.',rows=rows),indent=2))
if __name__=='__main__':main()
