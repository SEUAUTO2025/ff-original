"""Actual throughput and short-trajectory accuracy on complete preregistered runs."""
from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
ROOT=Path(__file__).resolve().parents[2];base=ROOT/'outputs/write_value_round1'
def draw(family,order):
    where=base/family;df=pd.read_csv(where/'stream_metrics.csv')
    style={'age4':('Key4 (Age4)','#252525','o'), '8-stock':('Max gap 8','#929292','s'),
           '8-scalar_0.5':('Gap 8 + pose bridge','#1670a9','D'),
           '8-pnp_only':('Gap 8 + pose-only bridge','#25a28d','^'),
           '6-clock_scalar_0.5':('Thin writes + pose bridge','#ce5d31','v')}
    fig,axes=plt.subplots(2,3,figsize=(10.7,6.35),layout='constrained')
    for j,seq in enumerate(order):
        sub=df[df.seq==seq]
        if sub.empty:continue
        title=seq.split('/',1)[1].replace('_processed_aligned','').replace('_train0','').replace('_train1','')
        axes[0,j].set_title(seq.split('/')[0].upper()+' / '+title,fontsize=11)
        for k,ax in zip(('ATE','RPE_t'),axes[:,j]):
            for uid,(name,color,symbol) in style.items():
                rows=sub[sub.policy==uid]
                if rows.empty:continue
                x=np.exp(np.log(rows.FPS).mean());y=rows[k].mean()
                ax.scatter(x,y,s=104 if uid=='8-stock' else 60,label=name,marker=symbol,
                           facecolor='none' if uid=='8-stock' else color,
                           edgecolor=color if uid=='8-stock' else 'white',linewidth=1.3 if uid=='8-stock' else .7,zorder=3)
            ax.grid(ls=':',alpha=.4);ax.margins(.15);ax.tick_params(labelsize=8)
            if k=='RPE_t':ax.set_xlabel('Inference throughput (FPS)',fontsize=9)
            if j==0:ax.set_ylabel('Sim(3) ATE (m)' if k=='ATE' else 'Adjacent translation RPE (m)',fontsize=9)
    legend={t:h for ax in axes[0] for h,t in zip(*ax.get_legend_handles_labels())}
    fig.legend(legend.values(),legend.keys(),ncol=3,loc='outside lower center',fontsize=9,frameon=False)
    fig.savefig(where/'quality_speed.png',dpi=160);plt.close(fig)
if __name__=='__main__':
    import sys
    what=sys.argv[1]
    draw(what,['kitti/07','vbr/pincio_train0_processed_aligned','7scenes/fire'] if what=='handoff' else ['kitti/02','vbr/campus_train1_processed_aligned','7scenes/redkitchen'])
