"""Paired contiguous-block bootstrap of GT local pose error on each measured prefix."""
import csv,json,numpy as np
from replay import ROOT
from metrics import rotation_rpe_deg,translation_rpe_m
B=ROOT/'outputs/write_value_round1'
def main():
    output=[]
    for family in ('handoff','confirm'):
        bb=B/family
        for base in sorted(bb.glob('**/r0/age4.json')):
            d=json.loads(base.read_text());mf=json.loads((ROOT/'evaluation/lingbot2_vs_abot_20261130/data'/d['seq']/'manifest.json').read_text());gt=np.load(mf['gt'])[:d['frames']]
            valid=np.isfinite(gt[:-1]).all((1,2))&np.isfinite(gt[1:]).all((1,2))
            def arr(P):
                A,C=P[:-1][valid],P[1:][valid];g,h=gt[:-1][valid],gt[1:][valid]
                return np.stack([translation_rpe_m(A,C,g,h,d['native_scale'])**2,rotation_rpe_deg(A,C,g,h)**2])
            with np.load(base.with_suffix('.npz')) as f:std=arr(f['poses'])
            # Resample paired contiguous blocks of frame transitions rather than treating frames as independent.
            rng=np.random.default_rng(657);n=std.shape[1];L=32
            starts=rng.integers(0,n-L+1,size=(5000,(n+L-1)//L))
            ids=(starts[:,:,None]+np.arange(L)).reshape(5000,-1)[:,:n];den=std[:,ids].mean(2)
            for p in base.parent.glob('*.npz'):
                if p.stem=='age4':continue
                with np.load(p) as f:A=arr(f['poses'])
                ratio=np.sqrt(A[:,ids].mean(2)/den);mean=np.sqrt(A.mean(1)/std.mean(1))
                for j,metric in enumerate(('translation','rotation')):
                    lo,hi=np.quantile(ratio[j],[.025,.975]);output.append(dict(suite=family,seq=d['seq'],frames=d['frames'],policy=p.stem,metric=metric,rmse_ratio=mean[j],lower=lo,upper=hi))
    with (B/'pose_intervals.csv').open('w') as f:
        w=csv.DictWriter(f,output[0]);w.writeheader();w.writerows(output)
if __name__=='__main__':main()
