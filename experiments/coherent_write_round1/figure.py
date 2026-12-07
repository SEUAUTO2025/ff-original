import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap

ROOT=Path(__file__).resolve().parents[2]
dst=ROOT/'outputs/write_value_round1/coherence'
from matplotlib import font_manager as fm
font = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
fm.fontManager.addfont(font)
fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
plt.rcParams.update({'font.family':fm.FontProperties(fname=font).get_name(),'font.size':12,'axes.unicode_minus':False})
sources=list(csv.DictReader((dst/'by_scene.csv').open()))
order={'KITTI 00':'kitti/00','KITTI 05':'kitti/05','VBR Spagna':'vbr/spagna_train0_processed_aligned','VBR Campus-1':'vbr/campus_train1_processed_aligned','7Scenes RedKitchen':'7scenes/redkitchen','7Scenes Pumpkin':'7scenes/pumpkin'}
keys=['translation','rotation','depth']
data=np.array([[float(next(r['coherent_split_ratio'] for r in sources if r['scene']==s and r['metric']==m)) for m in keys] for s in order.values()])
fig=plt.figure(figsize=(11.8,5.6),facecolor='white')
grid=fig.add_gridspec(1,2,left=.045,right=.97,top=.82,bottom=.13,width_ratios=[.86,1.14],wspace=.57)
ax=fig.add_subplot(grid[0]);ax.set_xlim(0,4.2);ax.set_ylim(-.05,4.35);ax.axis('off')
ax.set_title('每组均保留一个历史帧',loc='left',fontweight='bold',fontsize=15,pad=18)
for j,name in enumerate(['中间 8 组','最后 8 组']):
    ax.text(1.72+1.50*j,3.92,name,ha='center',color='#333D49')
for i,(label,vals) in enumerate([('同帧',['帧 A','帧 A']),('交错',['帧 A','帧 B'])]):
    y=3.09-i*1.08
    ax.text(.02,y,label,va='center',weight='bold')
    for j,val in enumerate(vals):
        x=1.15+j*1.5
        bg='#D7E8F0' if val=='帧 A' else '#F7DDBC'
        ax.add_patch(Rectangle((x,y-.31),1.15,.62,facecolor=bg,edgecolor='none'))
        ax.text(x+.575,y,val,ha='center',va='center',color='#253845',weight='bold')
ax.text(.02,1.12,'A、B 是连续两次真实写入。',fontsize=11)
ax.text(.02,.72,'实验同时交换 A 和 B，平均新旧帧的影响。',fontsize=10)
ax.text(.02,.32,'其余历史、浅层和当前帧相同。',fontsize=10)
ax=fig.add_subplot(grid[1]);cmap=LinearSegmentedColormap.from_list('teal',['#237A7B','#AED7C8','#F0F2EE'])
ax.imshow(data,cmap=cmap,vmin=.2,vmax=1,aspect='auto')
ax.set_xticks(range(3),['平移','旋转','深度']);ax.xaxis.tick_top()
ax.set_yticks(range(6),order.keys());ax.tick_params(length=0,pad=8)
ax.set_title('相对完整模型的读出偏差：同帧 / 交错',loc='left',fontsize=15,weight='bold',pad=15)
for i in range(6):
    for j in range(3):ax.text(j,i,f'{data[i,j]:.3f}',ha='center',va='center',color='white' if data[i,j]<.40 else '#162E32')
for sp in ax.spines.values():sp.set_visible(False)
fig.text(.045,.94,'LingBot 历史注意力的同帧对照',fontsize=19,weight='bold')
fig.text(.045,.045,'36 对历史写入，72 次查询。数值越小，读出越接近完整模型。',fontsize=10,color='#46545D')
fig.savefig(dst/'same_history.png',dpi=170,bbox_inches='tight')
plt.close(fig)
