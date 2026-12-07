"""Measured throughput and geometry quality on three short 7Scenes clips."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[2]/'outputs/surface_budget'
styles=[('full','Native','#23374d','s'),('matching','Matching only','#8d99a6','X'),
        ('guided','Guided · every tracked frame','#7e5cc8','D'),('quarter_border','Corners · every fourth','#d28e3c','v'),
        ('quarter_guided','Guided · every fourth','#168aad','o'),('quarter_memory','Guided + point reuse · every fourth','#b44762','P'),
        ('key4','Full keyframe every fourth','#21785c','^')]

def main():
    tables=json.loads((ROOT/'results.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(10.0,4.85),sharex=True,sharey=True)
    for ax,(model,title) in zip(axes,[('ling','LingBot-Map v2'),('abot','ABot-Recon')]):
        for key,label,color,marker in styles:
            if key not in tables[model]:continue
            r=tables[model][key]
            ax.scatter(r['speedup'],r['new_f1'],s=100,marker=marker,color=color,zorder=3,linewidth=.8,edgecolor='white')
        ax.set_title(title,loc='left',fontsize=13,weight='semibold'); ax.set_xlabel('Throughput relative to native (×)')
        ax.set_xlim(.75,3.4); ax.set_ylim(0,55); ax.set_xticks([1,1.5,2,2.5,3]); ax.grid(color='#dae0e7',lw=.6,zorder=0)
        for s in ['top','right']:ax.spines[s].set_visible(False)
    axes[0].set_ylabel('New-surface 3D F1 at 5 cm (%)')
    fig.suptitle('Speed and quality on newly visible surfaces',x=.09,ha='left',fontsize=17,weight='semibold')
    fig.text(.09,.875,'7Scenes · Pumpkin, Fire and Chess · 80 measured frames per clip · one RTX PRO 6000',color='#4d5964',fontsize=10)
    handles=[Line2D([],[],linestyle='',marker=m,color=c,label=n,markersize=8) for k,n,c,m in styles]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.51,.003),ncol=3,frameon=False,fontsize=9)
    fig.subplots_adjust(left=.09,right=.975,bottom=.285,top=.77,wspace=.12)
    fig.savefig(ROOT/'speed_quality.png',dpi=190,facecolor='white');plt.close(fig)

if __name__=='__main__':main()
