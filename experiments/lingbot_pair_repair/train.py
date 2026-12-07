"""Train the single and paired heads on identical observations and optimizer steps."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from model import RepairNet

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'outputs/lingbot_pair_repair'
FIELDS = ('rgb', 'prev_rgb', 'depth', 'support', 'K', 'prev_K', 'prev_from_cur', 'origin', 'target')


def collate(samples):
    # Training only needs these nine fields. Do not stack the dataset's convenience aliases.
    return {k: torch.stack([torch.as_tensor(sample[k]) for sample in samples]) for k in FIELDS}


def crop_mask(mask, roi):
    device = mask.device
    y = roi[:, 0, None, None] + torch.arange(128, device=device)[None, :, None]
    x = roi[:, 1, None, None] + torch.arange(192, device=device)[None, None, :]
    n = torch.arange(len(roi), device=device)[:, None, None]
    return mask[:, 0][n, y, x][:, None].bool()


def metrics(z, c, target, support):
    valid = torch.isfinite(target) & (target > .05) & (target < 10)
    hole = valid & ~support
    target = torch.where(valid, target, torch.ones_like(target))
    error = (z.clamp_min(1e-5).log() - target.log()).abs()
    # Measure actual 5 cm in the metric training/validation samples. At deployment
    # confidence is only a learned score and is not a metric-depth guarantee.
    hit = (z.detach() - target).abs() <= .05
    w = valid.to(z.dtype) * (1 + 4 * (~support).to(z.dtype))
    conf_loss = F.binary_cross_entropy(c.clamp(1e-5, 1-1e-5), hit.to(c.dtype), reduction='none')
    robust = F.smooth_l1_loss(error, torch.zeros_like(error), beta=.04, reduction='none')
    loss = ((robust + .03 * conf_loss) * w).sum() / w.sum().clamp_min(1)
    counts = torch.stack((hole.sum(), (hole*error.detach()).sum(), (hit & hole).sum(),
                          valid.sum(), (valid*error.detach()).sum(), (hit & valid).sum()))
    return loss, counts


@torch.no_grad()
def validate(models, loader, device):
    total = {name: torch.zeros(6, dtype=torch.float64) for name in models}
    for batch in loader:
        batch = {k:v.to(device) for k,v in batch.items()}
        inputs = [batch[k] for k in FIELDS[:-1]]
        support = crop_mask(batch['support'],batch['origin'])
        for name, model in models.items():
            model.eval()
            z, c = model(*inputs)
            total[name] += metrics(z,c,batch['target'],support)[1].cpu()
    result = {}
    for name, vals in total.items():
        n, e, hits, v, ve, vh = vals.tolist()
        if n == 0 or v == 0:
            raise RuntimeError(f'no valid withheld holes: {vals}')
        result[name] = dict(hole_pixels=int(n), hole_log_mae=e/n, hole_5cm=hits/n,
                            all_log_mae=ve/v, all_5cm=vh/v)
    return result


def save_weights(model, path):
    tmp = path.with_suffix('.tmp')
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},tmp)
    tmp.replace(path)


@torch.no_grad()
def check_history_effect(loader, device):
    """Keep pair weights fixed and replace the previous image by the current image."""
    models = {}
    for name in ('single','pair'):
        model = RepairNet(name).to(device)
        model.load_state_dict(torch.load(OUTPUT / f'{name}.pt', map_location=device, weights_only=True))
        models[name] = model.eval()
    counts = {name: torch.zeros(6, dtype=torch.float64) for name in ('single','pair','pair_self')}
    differences, scores = [], []
    for batch in loader:
        batch = {k:v.to(device) for k,v in batch.items()}
        inputs = [batch[k] for k in FIELDS[:-1]]
        support = crop_mask(batch['support'],batch['origin'])
        holes = (batch['target'] > .05) & (batch['target'] < 10) & ~support
        current = list(inputs)
        current[1] = current[0]
        current[5] = current[4]
        current[6] = torch.eye(4, device=device).repeat(len(current[0]),1,1)
        pair, conf = models['pair'](*inputs)
        pair_self, self_conf = models['pair'](*current)
        outputs = {'single':models['single'](*inputs), 'pair':(pair,conf), 'pair_self':(pair_self,self_conf)}
        for name, (z,c) in outputs.items():
            counts[name] += metrics(z,c,batch['target'],support)[1].cpu()
        differences.append((pair-pair_self).abs()[holes].cpu())
        scores.append(conf[holes].cpu())
    diffs = torch.cat(differences)
    result = {name:dict(n=int(v[0]), log_mae=float(v[1]/v[0]), within_5cm=float(v[2]/v[0]))
              for name, v in counts.items()}
    payload = dict(validation=result,
                   abs_pair_self_difference_cm={'median':float(diffs.quantile(.5)*100),
                                                'p95':float(diffs.quantile(.95)*100)},
                   cache_gate_fraction=float((torch.cat(scores)>=.5).float().mean()),
                   state_dict_sha256={name:hashlib.sha256((OUTPUT/f'{name}.pt').read_bytes()).hexdigest()
                                      for name in models},
                   training_best_steps=json.loads((OUTPUT/'training.json').read_text())['best_steps'])
    (OUTPUT/'validation_self.json').write_text(json.dumps(payload,indent=2)+'\n')
    return payload


def main():
    from data import PairTrainingDataset
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps',type=int,default=600)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--device',default='cpu')
    p.add_argument('--seed',type=int,default=1204)
    p.add_argument('--check-weights', action='store_true', help='reproduce validation and same-image control')
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device=torch.device(args.device)
    train=PairTrainingDataset(split='train')
    val=PairTrainingDataset(split='val')
    print('sizes',len(train),len(val),flush=True)
    if len(train) < args.batch or len(val)==0:
        raise RuntimeError('not enough split data')
    generator=torch.Generator().manual_seed(args.seed)
    kw=dict(batch_size=args.batch,num_workers=args.workers,collate_fn=collate,
            persistent_workers=args.workers>0)
    loader=DataLoader(train,shuffle=True,generator=generator,drop_last=True,**kw)
    val_loader=DataLoader(val,shuffle=False,**kw)
    if args.check_weights:
        print(check_history_effect(val_loader, device),flush=True)
        return
    models={}
    optimizers={}
    for name in ('single','pair'):
        torch.manual_seed(args.seed)
        models[name]=RepairNet(name).to(device)
        optimizers[name]=torch.optim.AdamW(models[name].parameters(),lr=.0015,weight_decay=1e-4)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    history=[]
    best={name:math.inf for name in models}
    best_steps={}
    it=iter(loader)
    sums={name:0. for name in models}
    for step in range(1,args.steps+1):
        try:
            batch=next(it)
        except StopIteration:
            it=iter(loader)
            batch=next(it)
        batch={k:v.to(device) for k,v in batch.items()}
        inputs=[batch[k] for k in FIELDS[:-1]]
        support=crop_mask(batch['support'],batch['origin'])
        for name,model in models.items():
            model.train()
            opt=optimizers[name]
            # Identical fixed-length schedule for the two arms.
            progress=step/args.steps
            opt.param_groups[0]['lr']=.0015*(.15+.85*(1+math.cos(math.pi*progress))/2)
            opt.zero_grad(set_to_none=True)
            z,c=model(*inputs)
            loss,_=metrics(z,c,batch['target'],support)
            if not torch.isfinite(loss):
                raise FloatingPointError((name,step))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step();sums[name]+=loss.item()
        if step%50==0:
            print('step',step,'recent losses',{n:round(sums[n]/50,5) for n in models},flush=True)
            sums={name:0. for name in models}
        if step in (1,args.steps) or step%100==0:
            val_results=validate(models,val_loader,device)
            for name, row in val_results.items():
                if row['hole_log_mae'] < best[name]:
                    best[name]=row['hole_log_mae']
                    best_steps[name]=step
                    save_weights(models[name],OUTPUT/f'{name}.pt')
            history.append(dict(step=step,validation=val_results))
            payload=dict(args=vars(args),train_samples=len(train),val_samples=len(val),
                         criterion='lowest held-out room hole log MAE',best_steps=best_steps,history=history)
            tmp=OUTPUT/'training.tmp'
            tmp.write_text(json.dumps(payload,indent=2)+'\n')
            tmp.replace(OUTPUT/'training.json')
            print('validation',step,val_results,flush=True)

    check_history_effect(val_loader, device)


if __name__=='__main__':
    main()
