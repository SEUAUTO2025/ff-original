"""Leave entire calibration videos out; audit what the installed read-response objective learns by layer."""
import json,csv,torch
from writer import OUT
from calibrate import ridge
torch.set_num_threads(2)
@torch.inference_mode()
def main():
    data=[torch.load(OUT/f'moments-{i}.pt',weights_only=True,map_location='cpu') for i in range(6)]
    keys=('ta','tb','ra','rb','ma','mb')
    total={k:sum(v[k]/(v['n'] if k.startswith('t') else v['nr']) for v in data) for k in keys}
    rows=[]
    for j,v in enumerate(data):
        G={k:total[k]-v[k]/(v['n'] if k.startswith('t') else v['nr']) for k in keys}
        T=ridge(G['ta'],G['tb'],torch.zeros_like(G['tb']),.10)
        R=ridge(G['ra'],G['rb'],torch.zeros_like(G['rb']),.12)
        M=ridge(G['ma'],G['mb'],T,.12)
        C=ridge(G['ra']+.15*G['ta'],G['rb']+.15*G['tb'],T,.06)
        for method,w in [('token',T),('response',R),('mass',M),('mixed',C)]:
            ratios={}
            for prefix in ('t','r','m'):
                gram,cross,energy=(v[prefix+suf] for suf in ('a','b','e'))
                loss=energy-2*(cross*w).sum((-2,-1))+(w*(gram@w)).sum((-2,-1))
                ratios[prefix]=loss.sum(1)/energy.sum(1).clamp_min(1.e-10)
            for l in range(24):
                rows.append(dict(heldout=v['record']['seq'],method=method,pair=l+1,token_ratio=ratios['t'][l].item(),page_conditional_response_ratio=ratios['r'][l].item(),attention_output_ratio=ratios['m'][l].item()))
    with (OUT/'heldout_layers.csv').open('w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
