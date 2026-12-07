"""Separate gain attributable to write age and 3D motion using train-only leave-one-video-out fits."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/write_value_round1/learned'
D_SPECIAL = 24 * 2 * 5 * 1024

def main():
    config = json.loads((OUT / 'frozen.json').read_text())
    rng = np.random.default_rng(319247)
    xs, groups, ys = [], [], []
    for idx, name in enumerate(config['sequences']):
        with np.load(OUT / 'calibration' / (name.replace('/','-')+'.npz')) as z:
            x, states = z['x'], z['states']
            target, donor = z['pairs'][:, :2].astype(int).T
            if idx == 0:
                features = np.r_[rng.choice(D_SPECIAL, 2048, False), rng.choice(np.arange(D_SPECIAL,states.shape[1]-2048), 2048, False)]
            latent = states[:, features].astype(np.float32)
            ys.append(latent[target]-latent[donor]); xs.append(x); groups.extend([idx] * len(x))
    x, y, groups = np.concatenate(xs), np.concatenate(ys), np.array(groups)
    age, motion = x[:,:2], x[:,2:16]
    perm = motion.copy()
    for g in range(len(config['sequences'])):
        for lag in (1,2,3):
            ids=np.flatnonzero((groups==g)&(age[:,0]==lag))
            perm[ids] = motion[rng.permutation(ids)]
    params = {'intercept':np.ones_like(age[:,:1]), 'age':age, 'signed_pose':np.column_stack((age,motion[:,:6])),
              'age_motion':np.column_stack((age,motion)), 'age_permuted_motion':np.column_stack((age,perm)),
              'motion_only':motion, 'age_rgb':np.column_stack((age,x[:,16:]))}
    output = {}
    for label, xx in params.items():
        grid=[]
        for reg in (.02,.15,1.):
            folds=[]
            for hold in range(len(config['sequences'])):
                tr,te=groups!=hold,groups==hold
                norm=np.sqrt(np.mean(xx[tr]**2,axis=0)).clip(1e-4,None)
                a=np.clip(xx/norm,-5.,5.)
                xxtr=a[tr]
                beta=np.linalg.solve(xxtr.T@xxtr/len(xxtr)+np.eye(a.shape[1],dtype=np.float32)*reg,xxtr.T@y[tr]/len(xxtr))
                residual=a[te]@beta-y[te]
                ratio=(residual.reshape(len(residual),2,-1)**2).mean((0,2))/(y[te].reshape(len(residual),2,-1)**2).mean((0,2))
                folds.append(ratio.tolist())
            grid.append({'regularization':reg,'folds':folds,'mean':float(np.mean(folds)),'group_mean':np.mean(folds,0).tolist()})
        output[label]=min(grid,key=lambda t:t['mean'])
    path=OUT/'state_attribution.json'
    path.write_text(json.dumps({'metric':'Mean cross-sequence latent MSE relative to copy. Each fold gives 5-special-token KV then camera-head KV. No velocity term. Within-video lag-stratified motion permutation preserves elapsed writes.', 'sequences':config['sequences'],'results':output},indent=2))
    for name,m in output.items():print(name,round(m['mean'],4),np.round(m['group_mean'],4))
if __name__=='__main__': main()
