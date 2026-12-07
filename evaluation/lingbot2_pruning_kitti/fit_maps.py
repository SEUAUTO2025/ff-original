"""Fit interval compensation on calibration only, using student inputs for later intervals."""
import sys
from pathlib import Path

import torch
from layout import OLD, OUT, ROOT, candidate, read, save
sys.path.insert(0,str(ROOT/'acc-research/experiments/lingbot2_training_free'))
import campaign as c

class StudentFitter(c.Fitter):
    def moments(self,a,b,held,region):
        G=torch.zeros((1024,1024),device='cuda',dtype=torch.float64)
        C=G.clone()
        E=0.
        for i,(r,teacher) in enumerate(zip(self.records,self.states)):
            if ((r['dataset'],r['scene']) in self.hold)!=held:continue
            x=self.inputs[i][:,region].reshape(-1,1024).cuda().double()
            y=teacher[b+1,:,region].reshape(-1,1024).cuda().double()
            delta=y-x
            w=self.weights[i]/len(x)
            G.addmm_(x.T,x,alpha=w)
            C.addmm_(x.T,delta,alpha=w)
            E+=float(delta.square().sum())*w
        return G,C,E

def fit_rollout(path, spec):
    from calibrate_state import CUTS, fit, map_paths

    policies = {'rollout_dense_v1': 'dense', 'rollout_sparse_v1': 'sparse'}
    method = spec['method']
    budget = spec['blocks']
    if method not in policies or budget not in CUTS:
        raise ValueError(f'Unsupported rollout method or budget: {method}, {budget}')
    cuts = [list(segment) for segment in CUTS[budget]]
    expected = candidate(budget, cuts, 'typed', method)
    if any(spec.get(k) != v for k, v in expected.items()):
        raise ValueError(f'Rollout spec must match its calibrated layout: {expected}')

    policy = policies[method]
    planned = [Path(item) for item in map_paths(budget, policy)]
    names = [str(f) for f in planned]
    if 'maps' in spec and spec['maps'] != names:
        raise ValueError(f'Existing maps disagree with the calibrated {method} result for {budget} blocks')
    # fit() owns checkpoint reuse and verifies weight hashes and upstream dependencies.
    files = [Path(item) for item in fit(budget, policy)]
    if files != planned or len(files) != len(cuts) or len(set(files)) != len(cuts):
        raise ValueError(f'Unexpected rollout map list for {budget} blocks and {policy}: {files}')
    for f in files:
        if not f.is_absolute() or not f.is_file():
            raise ValueError(f'Expected an existing absolute rollout map path: {f}')
        pair = torch.load(f, weights_only=True, map_location='cpu')
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
            or any(not torch.is_tensor(w) or w.shape != (1024, 1024) or w.dtype != torch.float32
                   or not torch.isfinite(w).all() for w in pair)):
            raise ValueError(f'Invalid typed rollout map: {f}')
    save(path, dict(spec, maps=names))


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('spec',type=Path)
    path=parser.parse_args().spec
    spec=read(path)
    if spec['method'].startswith('rollout_'):
        fit_rollout(path, spec)
        return
    c.OUT=OUT/'fit'
    data=read(OLD/'manifest.json')
    def map_name(a,b):
        return f'{a:02d}_{b:02d}_{spec["kind"]}.pt'
    maps=[]
    fitter=None
    model=None
    for j,(a,b) in enumerate(spec['cuts']):
        name=map_name(a,b)
        sequential=j>0 and spec['method']=='sequential'
        folder=OUT/'fit'/spec['id'] if sequential else OUT/'fit'
        dest=folder/'maps'/name
        if not sequential and (OLD/'maps'/name).exists():dest=OLD/'maps'/name
        if not dest.exists():
            if fitter is None:
                c.OUT=OUT/'fit'
                fitter=StudentFitter(data)
            c.OUT=folder
            if sequential:
                if model is None:
                    w=ROOT/'weight/lingbot-map-v2-base-streaming'
                    model=c.load_model(w/'model_weights.pt',config=w/'config.json',compile=False,depth=True)
                earlier=spec['cuts'][:j]
                c.configure(model,{'cuts':earlier},{end:torch.load(f,weights_only=True) for (_,end),f in zip(earlier,maps)})
                fitter.inputs=[]
                def capture(layer,t):
                    if layer==a:
                        idx=torch.cat((torch.arange(5,device=t.device),torch.linspace(5,t.shape[-2]-1,16,device=t.device).long()))
                        collected.append(t.reshape(-1,t.shape[-2],1024)[:,idx].float().cpu())
                for record in data['calibration']:
                    collected=[]
                    c.run(model,record,capture=capture)
                    xs=torch.cat(collected)
                    assert xs.shape==(record['frames'],21,1024)
                    fitter.inputs.append(xs)
                fitter.fit(a,b,spec['kind'])
                fitter.inputs=[]
            else:
                # Original ridge solver and teacher-trajectory moments.
                base=c.Fitter.__new__(c.Fitter)
                base.__dict__.update(fitter.__dict__)
                base.fit(a,b,spec['kind'])
        assert dest.exists()
        maps.append(str(dest))
    spec['maps']=maps
    save(path,spec)

if __name__=='__main__':
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    main()
