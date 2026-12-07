"""Report the within-clip distribution of the preregistered block 24 intervention."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parents[2]/'outputs/lingbot_block_geometry'
SCENES = [
    ('7scenes/office','Office'),('7scenes/fire_seq-03','Fire'),
    ('kitti/09','KITTI 09'),('vbr/diag_train0_processed_aligned','VBR Diag'),
    ('7scenes/chess_seq-03','Chess'),('7scenes/redkitchen_seq-03','Red Kitchen'),
    ('7scenes/pumpkin_seq-07','Pumpkin'),('kitti/07','KITTI 07'),('kitti/00','KITTI 00'),
    ('vbr/colosseo_train0_processed_aligned','VBR Colosseo')]

def main():
    with (OUT/'conditional_frames.csv').open() as f:
        data=[r for r in csv.DictReader(f) if int(r['block'])==24]
    assert set(s for s,_ in SCENES)=={r['scene'] for r in data}
    font = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font_manager.fontManager.addfont(font)
    family = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update({'font.family':family,'font.size':10,'axes.unicode_minus':False})
    fig,axes=plt.subplots(1,2,figsize=(11.0,5.25),sharey=True)
    colors=['#687780','#096a73']
    for ax,field,title in zip(axes,('gt_key_rot_delta_deg','covis_delta_cm'),('相对关键帧的旋转误差增量（°）','共视表面的三维分歧增量（cm）')):
        for y,(scene,name) in enumerate(SCENES):
            sel=[r for r in data if r['scene']==scene and r.get(field,'')!='']
            if not sel:
                continue
            vals=np.array([float(r[field]) for r in sel])
            lo,med,hi=np.nanquantile(vals,[.1,.5,.9])
            color=colors[int(sel[0]['group']=='confirm')]
            ax.plot([lo,hi],[y,y],color=color,linewidth=2)
            ax.plot(med,y,'o',color=color,markersize=6)
        ax.axvline(0,color='#454d54',lw=.9,ls='--')
        ax.axhline(3.5,color='#b9c3c6',lw=.8)
        ax.set_xlabel(title)
        ax.spines[['top','right','left']].set_visible(False)
        ax.grid(axis='x',color='#d9e0e3',linewidth=.55)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(SCENES)),[s[1] for s in SCENES]);axes[0].invert_yaxis()
    fig.suptitle('跳过同一个 block（第 24 个）对不同片段的影响',fontsize=15,ha='left',x=.13)
    fig.text(.13,.90,'点为普通帧中位数，线段为第 10–90 百分位。正值表示跳过后变差。共视表面仅在有深度真值的室内片段评分。',fontsize=9)
    fig.subplots_adjust(left=.16,right=.97,top=.83,bottom=.18,wspace=.16)
    handles=[Line2D([],[],marker='o',linestyle='',color=c,label=n) for c,n in zip(colors,('开发片段','确认片段'))]
    fig.legend(handles=handles,loc='lower left',bbox_to_anchor=(.13,.005),frameon=False,ncol=2)
    fig.savefig(OUT/'block24_geometry.png',dpi=170,facecolor='white')
    plt.close(fig)

if __name__=='__main__':
    main()
