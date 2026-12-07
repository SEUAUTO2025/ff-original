"""Distil retained-layer V on the same committed frames of the teacher and pruned student."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from quality_config import ROOT, CUTS, OLD, configure_base, fingerprint
from write_maps import OUT, STAGES, ValueStream, special_slices

VERSION = 'surviving-V-v1'
RIDGE = .10
STRENGTH = .50
PATCH_SAMPLES = 32
COMMIT_SAMPLES = 16


def save_tensor(path, value):
    tmp = path.with_suffix('.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def save_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def freeze():
    from lingbot_map2.utils.load_fn import uniform_keyframe_ids
    source = ROOT / 'outputs/lingbot_prune_correction/state_refit/protocol.json'
    rows = json.loads(source.read_text())['records']
    validation = json.loads((ROOT/'outputs/lingbot_prune_correction/stream/protocol.json').read_text())['cases']
    excluded = {(r['dataset'], r['scene']) for r in validation}
    records = []
    for r in rows:
        assert (r['dataset'],r['scene']) not in excluded
        commits = uniform_keyframe_ids(r['frames'],prefix=8,interval=4)
        ordinals = torch.linspace(len(commits)//2,len(commits)-1,COMMIT_SAMPLES).round().int().tolist()
        assert len(set(ordinals))==COMMIT_SAMPLES
        records.append(dict(dataset=r['dataset'],scene=r['scene'],commits=commits,ordinals=ordinals,
                            target_frames=[commits[i] for i in ordinals], images=r['images']))
    data = dict(version=VERSION,regions=['patch','special'],stages=STAGES, ridge=RIDGE,strength=STRENGTH,
                patch_samples=PATCH_SAMPLES, recipe='6 external train scenes; sparse interval 4; 16 mid/late commits per scene; 5 native special tokens / 32 spatially uniform patch samples. Per-head, per-stage centered affine delta, equal scene weight. Teacher and student share images, commit schedule and layer identities. Apply half the regularized prediction; freeze before downstream GT evaluation.',
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),records=records)
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'protocol.json'
    if path.exists():
        assert json.loads(path.read_text())==json.loads(json.dumps(data))
    else:
        save_json(path,data)
    return records


def weights_used(budget):
    return [fingerprint(OLD/'maps'/f'{a:02}_{b:02}_shared.pt') for a,b in CUTS[budget]] if budget else []


@torch.inference_mode()
def capture_one(model, rec, budget, index):
    """Capture the same physical layers, despite the different contiguous cache slot IDs."""
    output=OUT/'samples'/f'{budget}_{index}.pt'
    if output.exists():
        return
    if budget:
        configure_base(model,budget)
    else:
        model.pruning_skip,model.pruning_maps,model.pruning_capture=(),{},None
    wanted=set(rec['ordinals'])
    snapshots = {}
    patch_ids = torch.linspace(0,575,PATCH_SAMPLES,device=model.device).round().long()
    def observe(cache, indices):
        if cache.count not in wanted:
            return
        page=cache.pending['page']
        assert cache.special==5 and cache.patches==576
        selected = []
        for stage in STAGES:
            pool=cache.pool[indices[stage]]
            sp=torch.cat([pool[cache.patch_pages+p,1,sl] for p,sl in special_slices(cache)])
            patches=pool[page,1].index_select(0,patch_ids)
            selected.append(torch.cat((sp,patches)))
        snapshots[cache.count]=torch.stack(selected).cpu()
    stream=ValueStream(model,'capture',observer=observe,output_device='cuda')
    model._stream=stream
    try:
        for raw in rec['commits']:
            stream.online(rec['images'][raw],persistent=True)
    finally:
        stream.close()
    assert set(snapshots)==wanted
    frames=torch.stack([snapshots[i] for i in rec['ordinals']])
    assert list(frames.shape)==[COMMIT_SAMPLES,len(STAGES),5+PATCH_SAMPLES,16,64]
    output.parent.mkdir(exist_ok=True)
    save_tensor(output,dict(scene=rec['scene'],budget=budget,base=weights_used(budget),
                            ordinals=rec['ordinals'],stages=list(STAGES),features=frames))


def capture(budget, scene_ids):
    from lingbot_map2 import load_model
    rows=freeze()
    tasks=[(k,i) for i in scene_ids for k in (0,budget) if not (OUT/'samples'/f'{k}_{i}.pt').exists()]
    if not tasks:return
    cfg=ROOT/'weight/lingbot-map-v2-base-streaming'
    model=load_model(cfg/'model_weights.pt',config=cfg/'config.json',depth=False,compile=False)
    for k,i in tasks:
        print('collect',k,i,rows[i]['scene'],flush=True)
        capture_one(model,rows[i],k,i)


def statistics(x, y):
    # [frames,layers,tokens,heads,dim] -> one independent set of sums per layer and head.
    def pages(z):
        return z.permute(1,3,0,2,4).reshape(z.shape[1],z.shape[3],-1,z.shape[4]).double()
    x = pages(x); d = pages(y)-x
    return dict(count=x.shape[-2], x=x.sum(-2), d=d.sum(-2), xx=x.transpose(-1,-2)@x,
                xd=x.transpose(-1,-2)@d, energy=d.square().sum((-2,-1)))


def solve(items):
    n=sum(a['count'] for a in items)
    xm=sum(a['x'] for a in items)/n
    bias=sum(a['d'] for a in items)/n
    gram=sum(a['xx'] for a in items)/n-xm.unsqueeze(-1)*xm.unsqueeze(-2)
    rhs=sum(a['xd'] for a in items)/n-xm.unsqueeze(-1)*bias.unsqueeze(-2)
    reg=RIDGE*gram.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1.e-10)
    gain=torch.linalg.solve(gram+reg[...,None,None]*torch.eye(gram.shape[-1]),rhs)
    return {stage:dict(center=xm[j].float(),bias=(STRENGTH*bias[j]).float(),delta=(STRENGTH*gain[j]).float()) for j,stage in enumerate(STAGES)}


def energy_ratio(stat, maps):
    rows = {}
    for j,stage in enumerate(STAGES):
        w=maps[stage]['delta'].double()
        intercept=maps[stage]['bias'].double()-(maps[stage]['center'].double().unsqueeze(-2)@w).squeeze(-2)
        xw=(stat['x'][j].unsqueeze(-2)@w).squeeze(-2)
        pred_sq=(w*(stat['xx'][j]@w)).sum((-2,-1))+2*(xw*intercept).sum(-1)+stat['count']*intercept.square().sum(-1)
        targetdot=(w*stat['xd'][j]).sum((-2,-1))+(intercept*stat['d'][j]).sum(-1)
        numer=(stat['energy'][j]+pred_sq-2*targetdot).sum()
        denom=stat['energy'][j].sum()
        rows[str(stage)]=float(numer/denom.clamp_min(1.e-12))
    return rows


def fit(budget):
    rows=freeze()
    regions={'special':slice(0,5),'patch':slice(5,None)}
    moments={k:[] for k in regions}
    for i,r in enumerate(rows):
        teacher,student=[torch.load(OUT/'samples'/f'{k}_{i}.pt',map_location='cpu',weights_only=True) for k in (0,budget)]
        assert teacher['ordinals']==student['ordinals']==r['ordinals']
        assert teacher['scene']==student['scene']==r['scene']
        assert teacher['stages']==student['stages']==list(STAGES)
        assert student['base']==weights_used(budget) and not teacher['base']
        for region,select in regions.items():
            moments[region].append(statistics(student['features'][:,:,select],teacher['features'][:,:,select]))
    full={region:solve(values) for region,values in moments.items()}
    out=dict(version=VERSION,budget=budget,stages=list(STAGES),maps=full,base=weights_used(budget))
    held=[]
    for i,r in enumerate(rows):
        row={'scene':r['scene'],'dataset':r['dataset']}
        for region,values in moments.items():
            model=solve([s for j,s in enumerate(values) if j!=i])
            row[region]=energy_ratio(values[i],model)
        held.append(row)
    report=dict(version=VERSION,metric='held-out scene V squared error / old shared student V squared error, same teacher, layers and schedules',rows=held)
    save_json(OUT/f'b{budget}_leave_one.json',report)
    save_tensor(OUT/f'b{budget}_maps.pt',out)
    print('weights ready',budget,flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--budget',type=int,choices=(12,16),required=True)
    ap.add_argument('--capture',action='store_true')
    ap.add_argument('--fit',action='store_true')
    ap.add_argument('--scene',type=int,choices=range(6))
    ap.add_argument('--freeze',action='store_true')
    a=ap.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if a.freeze:freeze()
    if a.capture:capture(a.budget,range(6) if a.scene is None else [a.scene])
    if a.fit:fit(a.budget)
    if not(a.freeze or a.capture or a.fit):ap.error('pick a phase')
if __name__=='__main__':main()
