"""CPU reference: compare mixed-resolution reads and exact area correction against the 512 read."""
import json
from pathlib import Path
from math import log

import torch
import torch.nn.functional as F

from multigrid_detail_audit import backbone
from bootstrap import query_ids
from lingbot_map2.aggregator.base import finish_global,unpack_tokens
from lingbot_map2.aggregator.stream import prepare_global
from lingbot_map2.heads.camera_head import CameraHead
from lingbot_map2.heads.dpt_head import DPTHead
from lingbot_map2.utils.load_fn import load_images
from lingbot_map2.utils.pose_enc import decode_predictions


def heads(root):
    checkpoint=torch.load(root/'weight/lingbot-map-v2-base-streaming/model_weights.pt',map_location='cpu',weights_only=True,mmap=True)
    state=checkpoint.get('model',checkpoint)
    with torch.device('meta'):
        camera=CameraHead()
        depth=DPTHead(dim_in=2048,patch_size=16,output_dim=2,activation='exp',conf_activation='expp1')
    for module,prefix in ((camera,'camera_head.'),(depth,'depth_head.')):
        module.load_state_dict({k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)},assign=True)
        module.eval()
    return camera,depth


def infer(agg,camera,depth,x,prefix=None,area=1.,record=None):
    T=x.shape[1]
    features=[]
    stored=[]
    with torch.autocast('cpu',dtype=torch.bfloat16):
        tok,pos,rop=agg.embed(x,0 if prefix is None else 8)
        p=tok.shape[-2]
        for i,block in enumerate(agg.global_blocks):
            frame=agg.frame_blocks[i](tok.reshape(T,p,-1),pos=pos).reshape(1,T,p,-1)
            packed,q,k,v=prepare_global(block,frame,rop)
            if record is not None:
                selected=query_ids((x.shape[-2]//16,x.shape[-1]//16),T,q.device)
                record.append(q[0].index_select(1,selected).float())
            bias=None
            if prefix is None:
                stored.append((k,v))
            else:
                K,V=prefix[0][i]
                k=torch.cat((K,k),dim=2)
                v=torch.cat((V,v),dim=2)
                if area!=1.:
                    bias=torch.zeros(1,1,1,k.shape[2])
                    bias[:,:,:,:K.shape[2]-8*5]=log(area)
            out=F.scaled_dot_product_attention(q,k,v,attn_mask=bias)[0].transpose(0,1)
            tok=unpack_tokens(finish_global(block,packed,out),T,p,5)
            if i in (4,11,17,23):
                features.append(torch.cat((frame,tok),dim=-1))
    poses,bank=camera(features[-1].float(),None if prefix is None else prefix[1])
    if prefix is None:
        return stored,bank
    z,_=depth([f.float() for f in features],images=x.float(),patch_start_idx=5)
    pred=decode_predictions(dict(pose_enc=poses,depth=z),x.shape[-2:],output_device=torch.device('cpu'))
    return torch.from_numpy(pred['poses_c2w']).reshape(4,4),z.reshape(1,1,*x.shape[-2:])


def reconcile_key_basis(anchor,query_low,query_high):
    fitted=[]
    for (key,value),ql,qh in zip(anchor[0],query_low,query_high):
        gram=ql.transpose(1,2)@ql
        ridge=gram.diagonal(dim1=1,dim2=2).mean(1).clamp_min(1.e-6)*.15
        eye=torch.eye(gram.shape[-1],device=gram.device)
        weight=torch.linalg.solve(gram+ridge[:,None,None]*eye,ql.transpose(1,2)@(qh-ql))
        patch=key[0,:,:-40].float()
        change=patch@weight.transpose(1,2)
        cap=(.5*patch.norm(dim=2,keepdim=True)/change.norm(dim=2,keepdim=True).clamp_min(1.e-6)).clamp(max=1.)
        updated=key.clone()
        updated[0,:,:-40]=(patch+.75*cap*change).to(updated.dtype)
        fitted.append((updated,value))
    return fitted,anchor[1]


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    root=Path(__file__).resolve().parents[2]
    agg=backbone(root);camera,depth=heads(root)
    scale=336/576
    dst=root/'outputs/lingbot2_internal_compute/anchor_mass_audit.json'
    rows=[]
    for seq,start in [('7scenes/office',256),('kitti/09',640),('7scenes/stairs',128)]:
        paths=json.loads((root/'evaluation/lingbot2_vs_abot_20261130/data'/seq/'manifest.json').read_text())['images']
        small=lambda t:F.interpolate(t[0],(224,384),mode='bilinear',antialias=True,align_corners=False)[None]
        frames=load_images(paths[start-7:start+1])
        qh,ql=[],[]
        hi=infer(agg,camera,depth,frames,record=qh)
        low=infer(agg,camera,depth,small(frames),record=ql)
        corrected=reconcile_key_basis(hi,ql,qh)
        for dt in (1,8,24):
            current=load_images([paths[start+dt]])
            ref,Z=infer(agg,camera,depth,current,hi)
            for name,bank,area in [('uniform',low,1.),('full',hi,1.),('balanced',hi,scale),
                                   ('query_basis',corrected,scale)]:
                pose,z=infer(agg,camera,depth,small(current),bank,area)
                rotation=pose[:3,:3]@ref[:3,:3].T
                angle=torch.rad2deg(torch.acos(((rotation.trace()-1)/2).clamp(-1.,1.)))
                z=F.interpolate(z,Z.shape[-2:],mode='bilinear',align_corners=False)
                rows.append(dict(seq=seq,offset=dt,mode=name,camera_angle=float(angle),
                                 camera_center=float(torch.norm(ref[:3,3]-pose[:3,3])),
                                 absrel_to_native=float(((z-Z).abs()/Z.clamp_min(.001)).mean())))
            print(seq,dt,rows[-1],flush=True)
            dst.write_text(json.dumps({'scope':'Frozen first eight, no intervening commitments. One single read per offset; reference native 512 model output, not ground truth.','rows':rows},indent=2))
if __name__=='__main__':main()
