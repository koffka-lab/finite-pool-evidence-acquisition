"""Two decision endpoints for the same first-stage budget choices."""
from pathlib import Path
import argparse
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
parser=argparse.ArgumentParser()
parser.add_argument('results',type=Path)
parser.add_argument('output',type=Path)
args=parser.parse_args()
r=pd.read_csv(args.results/'certificate.csv')
a=pd.read_csv(args.results/'primary.csv')
c=r[r.epsilon==.10].merge(a,on=['method','cap'],validate='one_to_one')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
fig,axes=plt.subplots(1,2,figsize=(7.4,3.35))
M=['uniform','calibrated','multippi_dual','amppi','ppat_lean']
names=['Uniform gold','Calibrated score','MultiPPI (dual)','AM-PPI','PPAT (one proxy)']
colors=['#17243b','#047569','#b34d19','#4e68bc','#932766']
for i,ax in enumerate(axes):
    for j,m in enumerate(M):
        data=c[c.method==m].sort_values('cap')
        y=(data.mean_loss if i==0 else data.returns)
        ax.plot(data.cap*100,y,marker=['o','s','^','D','X'][j],color=colors[j],
                lw=1.6,ms=5.5,linestyle=['-','--','-.',':','--'][j],markeredgecolor='white',
                markeredgewidth=.4,label=names[j])
    ax.grid(axis='y',lw=.55,c='#d3dadd')
    ax.set_axisbelow(True)
    ax.set_xticks([25,40,60],['25%','40%','60%'])
    ax.set_xlim(22.5,62.5)
    ax.set_ylim((1.5,7.8) if i==0 else (0,140))
    ax.set_yticks([2,3,4,5,6,7] if i==0 else [0,30,60,90,120])
    ax.set_xlabel('Initial budget (% of census)')
    ax.set_title(['(a)  Absolute error (points)','(b)  Certificates returned (of 192)'][i],loc='left',fontsize=10,weight='bold')
    for sp in ['top','right']:ax.spines[sp].set_visible(False)
    ax.spines['bottom'].set_color('#7a8795')
    ax.spines['left'].set_visible(False)
    ax.tick_params(length=0,pad=4)
fig.subplots_adjust(bottom=.32,top=.88,left=.055,right=.985,wspace=.22)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,fontsize=8.5,frameon=False)
fig.savefig(args.output,metadata={'CreationDate':None,'ModDate':None})
